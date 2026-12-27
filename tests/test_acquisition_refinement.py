import json

import numpy as np
import pytest

from aea.agent.expert import ExpertAnswer, SimulatedExpert
from aea.agent.hypotheses import Action
from aea.agent.policies import HeuristicPolicy
from aea.config import SplitConfig, load_config
from aea.data import dataset
from aea.eval.evaluate import execute_run, make_env, prepare
from aea.eval.metrics import threshold_metrics
from aea.evidence.tools import ToolResult
from aea.lmm.client import QwenVLClient
from aea.lmm.parser import parse_hypotheses
from aea.perception.clustering import candidate_partition, cluster


@pytest.fixture
def environment():
    cfg = load_config("configs/smoke.yaml")
    return make_env(cfg, prepare(cfg), QwenVLClient(cfg.lmm))


def test_candidate_merge_bounds_chains_and_leaves_unsupported_regions_unresolved():
    vectors = np.array([[0.], [.05], [.51], [.56], [1.04], [1.09], [3.]])
    raw, count, _ = cluster(vectors, radius=.30)
    unchanged, _ = candidate_partition(vectors, radius=.30)
    np.testing.assert_array_equal(raw, unchanged)
    refined, stats = candidate_partition(vectors, radius=.30, merge_factor=2., min_support=2)
    assert count == stats["raw_candidate_count"] == 4
    assert stats["merged_candidate_count"] == 3
    assert stats["retained_candidate_count"] == 2
    assert refined[0] != refined[4]
    assert refined[-1] == -1
    assert sum(stats["candidate_sizes"]) == 6


def test_empty_relation_does_not_charge_and_masks_observed_unannotated_endpoint(environment):
    env = environment
    i, second, missing = env.pool[:3]
    anchor, label = next(iter(env.initial_labels.items()))
    env.expert = SimulatedExpert({anchor: label}, 4., env.config.agent.costs, env.history)
    action = env._make("relation", anchor, missing)
    _, _, _, info = env.step(action)
    assert not info["outcome"]["available"]
    assert env.expert.remaining == 4.
    assert env.expert.empty_cost_saved == 2.
    assert missing in env.unavailable_expert_regions
    assert env._rejection_reason(env._make("relation", second, missing)) == "observed_unannotated_region"
    assert env._rejection_reason(env._make("label", missing)) == "observed_unannotated_region"
    env._remember_expert_answer(ExpertAnswer("relation", i, second, relation="same", available=True))
    assert env._rejection_reason(env._make("relation", second, i)) == "already_resolved_or_queried_pair"
    env.reset()
    assert not env.unavailable_expert_regions


def test_initial_anchor_is_an_available_relation_endpoint():
    cfg = load_config("configs/smoke.yaml")
    prepared = prepare(cfg)
    env = make_env(cfg, prepared, QwenVLClient(cfg.lmm))
    anchor, label = next(iter(env.initial_labels.items()))
    candidate, truth = next(iter(prepared.dataset.oracle_truth.items()))
    answer = env.expert.query("relation", candidate, anchor)
    assert answer.available
    assert answer.relation == ("same" if truth == label else "different")
    assert env._rejection_reason(env._make("label", anchor)) == "already_anchored"


def test_opt_in_empty_answer_charges_respect_remaining_budget():
    expert = SimulatedExpert({}, .5, {"label": 1., "relation": 2., "attribute": 1.}, [1, 2],
                             charge_unavailable_answers=True)
    assert expert.query("relation", 1, 2).reason == "Insufficient expert budget"
    assert expert.remaining == .5 and expert.charged_cost == 0.


def test_heuristic_distinguishes_shift_and_mixture_and_discounts_repetition(environment):
    env = environment
    region = env.pool[0]
    policy = HeuristicPolicy()
    counter = env._make("test_counterfactual", region, factor="illumination", suggested=.9)
    mixture = env._make("test_mixture", region, suggested=.9)
    stop = Action("stop")
    env.belief.weights[region] = np.array([.04, .42, .46, .04, .04])
    assert policy.select(env, [counter, mixture, stop]) == counter
    env.belief.weights[region] = np.array([.04, .42, .04, .46, .04])
    assert policy.select(env, [counter, mixture, stop]) == mixture

    env.belief.weights[region] = np.array([.04, .42, .46, .04, .04])
    initial = policy.score(env, counter)
    env.recent_tools.extend(["test_counterfactual"] * 8)
    env.history[region].extend([ToolResult("test_counterfactual", region)] * 3)
    discounted = policy.score(env, counter)
    assert discounted["score"] < initial["score"]
    assert discounted["recent_tool_discount"] < 1.
    assert policy.select(env, [counter, stop]) == stop
    assert policy.selection_reason == "no_action_above_gain_floor"


def test_policy_validates_and_executes_model_class_and_factor(environment, monkeypatch):
    env = environment
    region = env.pool[0]
    target = next(label for label in env.known_names if label != env.predictions[region])
    second = env.predictions[region]
    rows = [
        {"region_id": region, "hypothesis_type": "shift", "class_id": target, "factor": "baseline",
         "evidence_ids": ["scores", "forged"], "suggested_tools": ["test_counterfactual"]},
        {"region_id": region, "hypothesis_type": "mixture", "class_ids": [second, target],
         "suggested_tools": ["test_mixture"]},
    ]
    monkeypatch.setattr(env.client, "generate", lambda _: json.dumps(rows))
    def compatible(spectrum, label, factor):
        return {"available": True, "explained": True, "class_id": label, "factor": factor}

    monkeypatch.setattr(env.tools.conditions, "test", compatible)
    hypotheses = env.plan(region).hypotheses
    assert hypotheses[0].evidence == ("scores",)
    counter = env._tool_action("test_counterfactual", region, hypotheses, None)
    mixture = env._tool_action("test_mixture", region, hypotheses, None)
    assert (counter.class_id, counter.factor) == (target, "baseline")
    assert set(mixture.class_ids) == {second, target}
    assert set(env._execute_tool(mixture).structured["weights"]) == {f"known:{target}", f"known:{second}"}
    env.step(counter)
    assert env.memory.assignments[region] == f"k:{target}"


def test_parser_repairs_once_and_disallows_unknown_action_parameters():
    response = """```json
    [{"region_id": 4, "hypothesis_type": "shift", "class_id": 99, "factor": "bogus",
      "suggested_tools": ["test_counterfactual"], "rationale": "a, }",},
     {"region_id": 4, "hypothesis_type": "mixture", "class_ids": [1, 1],
      "suggested_tools": ["test_mixture"],},]
    ```"""
    result = parse_hypotheses(response, 4, known_ids={1, 2}, factors=("baseline",))
    assert len(result.hypotheses) == 2
    assert all(not item.suggested_tools for item in result.hypotheses)
    assert result.hypotheses[0].rationale == "a, }"
    assert set(result.issues) == {"trailing_comma_repaired", "unsupported_counterfactual_parameters",
                                  "unsupported_mixture_endmembers"}
    broken = parse_hypotheses(response.replace("},]", "},", 1), 4)
    assert broken.hypotheses[0].source == "parse_fallback"


def test_opt_in_tool_budget_and_new_metrics_are_emitted(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.agent.tool_budget = cfg.agent.costs["tool"]
    metrics, summary = execute_run(cfg, tmp_path)
    assert summary["tool_calls"] == 1
    assert summary["tool_budget_remaining"] == pytest.approx(0.)
    assert summary["expert_budget_utilization"] <= 1.
    assert metrics["k_holdout_used"] <= metrics["k_hat"]
    assert metrics["k_initial_raw"] >= metrics["k_initial_refined"]
    assert metrics["support"]["shift"] > 0 and metrics["support"]["mixture"] > 0
    records = [json.loads(line) for line in (tmp_path / "trajectory.jsonl").read_text().splitlines()]
    assert any(row["action_score_breakdown"] for row in records)
    assert any(item["reason"] == "tool_budget" for row in records for item in row["rejected_actions"])
    assert threshold_metrics({1: 1, 2: 4}, {1: .6, 2: .3}, {1}, .5) == {
        "detector_known_fpr": 1., "detector_unknown_recall": 0., "detector_rejected_regions": 1,
    }


def test_controlled_mixture_and_shift_only_modify_independent_known_holdout(monkeypatch):
    cube, truth, _, _ = dataset.synthetic(42)
    monkeypatch.setattr(dataset, "read_mat", lambda *args: (cube, truth))
    config = SplitConfig(name="paviau", labeled_per_class=4)
    natural = dataset.load_dataset(config, 42)
    config.diagnostic_shift = config.diagnostic_mixture = True
    perturbed = dataset.load_dataset(config, 42)
    assert set(perturbed.diagnostic_tags.values()) == {"shift", "mixture"}
    assert natural.known_labeled == perturbed.known_labeled
    assert natural.test_truth == perturbed.test_truth
    for i in natural.training_ids:
        np.testing.assert_array_equal(natural.scene.regions[i].spectrum, perturbed.scene.regions[i].spectrum)
    for i, tag in perturbed.diagnostic_tags.items():
        assert perturbed.test_truth[i] in config.known_classes
        assert not np.allclose(natural.scene.regions[i].spectrum, perturbed.scene.regions[i].spectrum)
