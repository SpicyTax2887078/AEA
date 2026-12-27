"""Construct evaluation episodes while keeping holdout labels outside the policy."""

import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from aea.agent.environment import EvidenceEnv
from aea.agent.expert import SimulatedExpert
from aea.agent.loop import run_episode
from aea.agent.policies import HeuristicPolicy, LMMPolicy, RandomPolicy, RLPolicy
from aea.config import Config
from aea.data.dataset import Dataset, Scene, load_dataset
from aea.data.spectral_library import SpectralLibrary
from aea.evidence.knowledge import KnowledgeBase
from aea.evidence.tools import EvidenceTools
from aea.lmm.client import QwenVLClient
from aea.perception.autoencoder import Reconstruction
from aea.perception.baselines import HyperCASRBaseline
from aea.perception.calibration import calibrate_threshold
from aea.perception.classifier import KnownClassifier
from aea.perception.encoder import SpectralSpatialEncoder
from aea.utils.io import write_json
from aea.utils.logging import provenance
from aea.utils.seed import seed_everything
from .leakage_check import verify_split
from .metrics import detection_metrics, evaluate_predictions, threshold_metrics

LOGGER = logging.getLogger(__name__)
METHODS = ("hypercasr","gcd","prism","agcd","stitched","fixed","aea")


@dataclass
class Prepared:
    dataset: Dataset
    encoder: SpectralSpatialEncoder
    detector: HyperCASRBaseline
    features: dict
    predictions: dict
    novelty: dict
    probabilities: dict
    references: dict
    samples: dict
    library: SpectralLibrary
    knowledge: KnowledgeBase
    names: dict
    attributes: dict
    source: str
    unknown_threshold: float | None = None
    calibration: dict | None = None


def _read_mapping(path):
    return {int(label):value for label,value in json.loads(Path(path).read_text(encoding="utf-8")).items()} if path else {}


def scene_identity(config: Config):
    if config.data.name == "synthetic":
        return f"synthetic:{config.seed}"
    # Content-based identity prevents accidental train/target reuse through aliases or copies.
    path = (Path(config.data.root).expanduser()/config.data.cube).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def prepare(config: Config, dataset: Dataset | None = None):
    seed_everything(config.seed)
    dataset = dataset or load_dataset(config.data,config.seed)
    verify_split(dataset)
    regs = dataset.scene.regions
    train = list(dataset.known_labeled)
    labels = np.array(list(dataset.known_labeled.values()))
    encoder = SpectralSpatialEncoder(config.model,config.data.pca_dim,config.seed)
    with threadpool_limits(limits=1):
        encoder.fit([regs[i] for i in train],labels)
        ids = dataset.training_ids
        values = encoder.transform([regs[i] for i in ids])
        by_id = dict(zip(ids,values))
        z = np.stack([by_id[i] for i in train])
        reconstruction = Reconstruction().fit(z,labels)
        detector = HyperCASRBaseline(KnownClassifier().fit(z,labels),reconstruction,
                                     config.model.unknown_threshold)
        pred,novelty,probabilities = detector.inspect(values)
        pool_novelty = np.array([novelty[ids.index(i)] for i in dataset.unlabeled_pool])
        threshold, calibration = calibrate_threshold(
            config.model, reconstruction, z, labels, pool_novelty, seed=config.seed)
        detector = replace(detector, threshold=float(threshold))
        calibration["effective_threshold"] = float(threshold)
        calibration["pool_size"] = int(len(dataset.unlabeled_pool))
        calibration["pool_rejected_count"] = int(np.count_nonzero(pool_novelty >= threshold))
        calibration["pool_rejected_rate"] = (calibration["pool_rejected_count"] / len(pool_novelty)
                                             if len(pool_novelty) else None)
        calibration["novelty_quantiles"] = [float(x) for x in np.quantile(pool_novelty, [0.1, 0.5, 0.9])] if len(pool_novelty) else []
        LOGGER.info("Calibration mode=%s selected=%s threshold=%.4f", calibration.get("requested_mode"),
                    calibration.get("selected_mode"), float(threshold))
    samples = {int(label):[regs[i].spectrum for i in train if dataset.known_labeled[i]==label] for label in np.unique(labels)}
    refs = {k:np.mean(v,axis=0) for k,v in samples.items()}
    return Prepared(dataset,encoder,detector,by_id,dict(zip(ids,map(int,pred))),dict(zip(ids,map(float,novelty))),
                    dict(zip(ids,probabilities)),refs,samples,SpectralLibrary(config.data.spectral_library,dataset.scene.wavelengths),
                    KnowledgeBase(config.data.knowledge_base),_read_mapping(config.data.class_names),
                    _read_mapping(config.data.expert_attributes),scene_identity(config),
                    float(threshold), calibration)


def make_env(config, prepared, client, method="aea", reward=None):
    d = prepared.dataset
    # Shared image storage is read only; the tool registry limits access to train region IDs and masks each crop.
    scene = Scene(d.scene.cube,d.scene.wavelengths,d.scene.regions)
    tools = EvidenceTools(scene,d.training_ids,prepared.features,prepared.references,prepared.samples,
                          prepared.library,prepared.knowledge,config.agent.costs["tool"])
    oracle = SimulatedExpert({**d.oracle_truth, **d.known_labeled},config.agent.budget,config.agent.costs,d.training_ids,prepared.names,
                             prepared.attributes,config.agent.charge_unavailable_attribute,
                             config.agent.charge_unavailable_answers,config.agent.max_empty_expert_queries)
    known_names = {i:prepared.names.get(i,f"class_{i:02}") for i in d.known_classes}
    threshold = prepared.unknown_threshold if prepared.unknown_threshold is not None else config.model.unknown_threshold
    return EvidenceEnv(config,initial_labels=d.known_labeled,pool=d.unlabeled_pool,features=prepared.features,
                       known_predictions=prepared.predictions,novelty=prepared.novelty,
                       probabilities=prepared.probabilities,tools=tools,expert=oracle,client=client,
                       known_names=known_names,method=method,reward=reward,unknown_threshold=threshold)


def _encode_holdout(prepared):
    d = prepared.dataset
    z = prepared.encoder.transform([d.scene.regions[i] for i in d.test])
    label, novelty, _ = prepared.detector.inspect(z)
    return z, label, novelty


def _infer(env, prepared, holdout=None, prototype_map=None):
    d = prepared.dataset
    z, label, novelty = _encode_holdout(prepared) if holdout is None else holdout
    bank = env.prototypes if prototype_map is None else prototype_map
    novel_keys = sorted(key for key in bank if key.startswith(("u:", "e:")))
    prototypes = np.stack([bank[key][0] for key in novel_keys]) if novel_keys else None
    predictions, evidence, novelty_by_id = {}, {}, {}
    threshold = env.unknown_threshold
    cfg = env.config.model
    assignment_radius = cfg.cluster_assignment_radius or cfg.cluster_radius * 1.7
    for at,i in enumerate(d.test):
        key = f"k:{label[at]}" if novelty[at] < threshold else "?"
        if novelty[at] >= threshold and prototypes is not None:
            distances = np.linalg.norm(prototypes-z[at],axis=1)
            nearest = int(distances.argmin())
            if distances[nearest] <= assignment_radius:
                key = novel_keys[nearest]
        predictions[i] = key
        novelty_by_id[i] = float(novelty[at])
        evidence[i] = (env.memory.entries[key].evidence_source if key in env.memory.entries else
                       ["known_class_reconstruction"] if key.startswith("k:") else [])
    return predictions,evidence,novelty_by_id


class FixedEvidencePolicy:
    """Fixed tool order with the same candidate set and budgets as AEA."""
    ORDER = ("test_counterfactual","test_mixture","compare_spectra","label")

    def select(self,env,actions):
        candidates = list(dict.fromkeys(action.region for action in actions if action.region is not None))
        candidates.sort(key=lambda i:len(env.history[i]), reverse=True)
        for i in candidates:
            for kind in self.ORDER:
                eligible = [a for a in actions if a.region == i and a.type == kind]
                if eligible:
                    return eligible[0]
        return next(a for a in actions if a.type=="stop")


def execute_run(config: Config, directory, method="aea", prepared=None, checkpoint=None, client=None):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    output = Path(directory)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"config.json",asdict(config))
    write_json(output/"provenance.json",provenance())
    start = perf_counter()
    prepared = prepared or prepare(config)
    write_json(output/"calibration.json", prepared.calibration or {})
    client = client or QwenVLClient(config.lmm,config.model.device)
    client.log_path = output/"lmm.jsonl" if config.lmm.log else None
    env = make_env(config,prepared,client,method=method)
    policies = {"heuristic":HeuristicPolicy,"lmm":LMMPolicy,"random":lambda:RandomPolicy(config.seed)}
    if method == "fixed":
        policy = FixedEvidencePolicy()
    elif config.agent.policy == "rl":
        from aea.rl.q_network import QNetwork
        policy_data = QNetwork.load(checkpoint or config.rl.checkpoint)
        if prepared.source in policy_data.training_sources:
            raise ValueError("Checkpoint was trained on this target scene")
        if policy_data.method != method:
            raise ValueError(f"Checkpoint action space {policy_data.method!r} does not match {method!r}")
        policy = RLPolicy(policy_data,0.,config.seed)
    else:
        policy = policies[config.agent.policy]()
    initial_prototypes = dict(env.prototypes)
    with threadpool_limits(limits=1):
        summary = run_episode(env,policy,output)
        holdout = _encode_holdout(prepared)
        predictions, traceability, test_novelty = _infer(env, prepared, holdout)
        initial_predictions, _, _ = _infer(env, prepared, holdout, initial_prototypes)
    guesses = {}
    for key,entry in env.memory.entries.items():
        guesses[key] = list(dict.fromkeys([name for name in [entry.candidate_name,*(
                         name for region,value in env.memory.assignments.items() if value == key
                         for name in env.memory.candidates.get(region,[]))] if name]))
    dataset = prepared.dataset
    prototype_keys = list(env.prototypes)
    metrics = evaluate_predictions(dataset.test_truth,predictions,dataset.known_classes,
                                   predicted_k=sum(key.startswith(("e:","u:")) for key in prototype_keys),
                                   names=prepared.names,suggestions=guesses,diagnostic_tags=dataset.diagnostic_tags,
                                   provenance=traceability)
    metrics["k_raw"] = len(prototype_keys)
    metrics["k_candidate"] = sum(key.startswith("u:") for key in prototype_keys)
    metrics["k_confirmed"] = sum(key.startswith("e:") for key in prototype_keys)
    metrics["k_initial_raw"] = env.cluster_stats["raw_candidate_count"]
    metrics["k_initial_refined"] = env.cluster_stats["retained_candidate_count"]
    metrics["k_holdout_used"] = len({key for key in predictions.values() if key.startswith(("u:", "e:"))})
    metrics.update(detection_metrics(dataset.test_truth, test_novelty, dataset.known_classes))
    metrics.update(threshold_metrics(dataset.test_truth, test_novelty, dataset.known_classes, env.unknown_threshold))
    initial = evaluate_predictions(dataset.test_truth, initial_predictions, dataset.known_classes)
    metrics["initial_discovery_rate"] = initial["discovery_rate"]
    metrics["initial_unknown_acc"] = initial["unknown_acc"]
    delta = metrics["discovery_count"] - initial["discovery_count"]
    metrics["episode_discovery_count_delta"] = delta
    metrics["episode_discovery_delta_per_expert_cost"] = delta / summary["expert_cost"] if summary["expert_cost"] else None
    for key in ("tool_available_rate", "tool_assignment_change_rate", "tool_top_share",
                "expert_answer_rate", "expert_budget_utilization", "expert_cost_per_valid_answer"):
        metrics[key] = summary[key]
    summary.update(total_runtime_seconds=perf_counter()-start, data=config.data.name, seed=config.seed,
                   unknown_threshold=float(env.unknown_threshold),
                   calibration=prepared.calibration or {},
                   available_library_spectra=len(prepared.library.entries), split_seed=config.data.seed
                   if config.data.seed is not None else config.seed)
    write_json(output/"summary.json",summary)
    write_json(output/"metrics.json",metrics)
    save_map(output,dataset,predictions,env.memory.assignments)
    LOGGER.info("%s data=%s seed=%s backend=%s expert_cost=%.2f unknown_acc=%s",
                method,config.data.name,config.seed,client.backend,summary["expert_cost"],metrics["unknown_acc"])
    return metrics,summary


def save_map(output, dataset, predictions, assignments):
    keys = sorted(set(predictions.values())|set(assignments.values())|{"?"})
    codes = {key:value for value,key in enumerate(keys,1)}
    labels = np.zeros(dataset.scene.cube.shape[:2],dtype=np.int32)
    roles = np.zeros_like(labels,dtype=np.uint8)
    for group,role in ((assignments,1),(predictions,2)):
        for i,key in group.items():
            indices = dataset.scene.regions[i].indices
            labels.flat[indices] = codes[key]
            roles.flat[indices] = role
    np.savez_compressed(output/"classification_map.npz",labels=labels,roles=roles)
    write_json(output/"map_legend.json",{"codes":{code:key for key,code in codes.items()},
                                       "roles":{"0":"outside evaluated regions","1":"train/pool","2":"holdout"}})


def write_table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
