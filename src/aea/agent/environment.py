"""Budgeted acquisition environment with masked candidate actions."""

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from aea.config import AgentConfig, Config, LMMConfig, ModelConfig
from aea.eval.leakage_check import check_observation
from aea.evidence.evidence_builder import EvidenceBuilder
from aea.evidence.tools import EvidenceTools, ToolResult
from aea.lmm.parser import parse_hypotheses
from aea.lmm.prompts import build_hypothesis_prompt
from aea.perception.baselines import AGCDBaseline, HSIGCDBaseline, StitchedBaseline
from .belief import BeliefState
from .expert import SimulatedExpert
from .hypotheses import ACTIONS, KINDS, Action, Hypothesis, HypothesisSet
from .memory import CategoryMemory


@dataclass(frozen=True)
class PolicyConfig:
    seed: int
    agent: AgentConfig
    model: ModelConfig
    lmm: LMMConfig
    reward_weights: dict


class EvidenceEnv:
    def __init__(self, config: Config, *, initial_labels: dict, pool: list[int],
                 features: dict, known_predictions: dict, novelty: dict, probabilities: dict,
                 tools: EvidenceTools, expert: SimulatedExpert, client, known_names: dict,
                 method="aea", reward: Callable | None = None, unknown_threshold: float | None = None):
        self.config = PolicyConfig(config.seed,config.agent,config.model,config.lmm,dict(config.rl.reward_weights))
        self.pool, self.features = pool, features
        self.predictions, self.novelty, self.probabilities = known_predictions, novelty, probabilities
        self.tools, self.expert, self.client, self.known_names = tools, expert, client, known_names
        self.initial_labels, self.method, self.reward = initial_labels, method, reward
        self.unknown_threshold = float(unknown_threshold if unknown_threshold is not None else config.model.unknown_threshold)
        self.builder = EvidenceBuilder(tools, config.lmm.input_mode)
        self.reset()

    def reset(self):
        self.expert.reset()
        self.belief = BeliefState()
        self.memory = CategoryMemory(self.features, {i:r.spectrum for i,r in self.tools.regions.items()},
                                     set(self.initial_labels.values()),self.config.seed)
        self.memory.names.update({f"k:{k}":v for k,v in self.known_names.items()})
        self.memory.anchors.update(self.initial_labels)
        self.belief.anchors.update(self.initial_labels)
        self.history = {i:[] for i in self.features}
        self.planned, self.evidence, self.done = {}, {}, set()
        self.executed = set()
        self.t, self.tool_spend, self.tool_calls = 0, 0., 0
        self.prototypes = {}
        for i in self.features:
            self.belief.register(i,self.novelty[i],1-float(max(self.probabilities[i])))
            self.memory.assignments[i] = self.memory.class_key(self.initial_labels.get(i,self.predictions[i]))
            if i in self.initial_labels:
                self.belief.weights[i] = np.eye(len(KINDS))[0]
                self.belief.sources[i].append("initial_label")
        rejected = [i for i in self.pool if self.novelty[i] >= self.unknown_threshold]
        for i in rejected:
            self.memory.assignments[i] = "?"
        if self.method != "hypercasr":
            self._cluster_candidates(rejected)
        self.refresh()
        return self.observe()

    def _cluster_candidates(self,rejected):
        if not rejected:
            return
        values = np.stack([self.features[i] for i in rejected])
        cfg = self.config.model
        if self.method == "prism":
            # Lightweight stability proxy: tighter novelty, cosine distance and stable known anchors.
            cutoff = min(.95,self.unknown_threshold+.06)
            inside = [i for i in rejected if self.novelty[i] < cutoff]
            for i in inside:
                self.memory.assignments[i] = f"k:{self.predictions[i]}"
            rejected = [i for i in rejected if self.novelty[i] >= cutoff]
            if not rejected:
                return
            values = np.stack([self.features[i] for i in rejected])
        estimator = HSIGCDBaseline(cfg.clustering,cfg.cluster_radius,cfg.cluster_k,self.config.seed)
        labels,_,_ = estimator.discover(values)
        keys = {label:self.memory.new_id() for label in sorted(set(labels)-{-1})}
        for i,label in zip(rejected,labels):
            self.memory.assignments[i] = keys.get(label, "?")
            if label >= 0:
                self.belief.sources[i].append("candidate_clustering")

    def refresh(self):
        self.prototypes = self.memory.refresh(self.belief.sources, self.config.agent.min_new_support)

    def observe(self):
        remaining = self.expert.remaining
        total = max(self.expert.initial_budget,1.)
        provisional = sum(key.startswith("u:") for key in self.prototypes)
        return {"step":self.t, "budget_remaining":remaining, "budget_fraction":remaining/total,
                "tool_calls":self.tool_calls, "prototype_count":len(self.prototypes),
                "candidate_count":provisional, "unresolved_fraction":sum(
                    self.memory.assignments[i]=="?" for i in self.pool)/max(1,len(self.pool)),
                "anchored_regions":len(self.memory.anchors)-len(self.initial_labels),
                "mean_novelty":float(np.mean([self.novelty[i] for i in self.pool]))}

    def scores(self,i):
        return {"unknown":self.novelty[i], "known_candidate":self.predictions[i],
                "uncertainty":1.-float(max(self.probabilities[i]))}

    def plan(self,i):
        if i in self.planned:
            return self.planned[i]
        cfg = self.config.agent
        if cfg.use_lmm:
            package = self.builder.build(i,self.scores(i),self.history[i])
            history = self.memory.retrieve(self.features[i],i) if cfg.use_memory else []
            if self.config.lmm.input_mode != "full":
                history = []
            check_observation(package.text)
            self.evidence[i] = package.text
            messages = build_hypothesis_prompt(package,list(self.known_names.values()),history)
            hypotheses = parse_hypotheses(self.client.generate(messages),i)
        else:
            hypotheses = HypothesisSet(i,[
                Hypothesis(i,"new",confidence=self.novelty[i],source="rule",suggested_tools=("label","compare_spectra")),
                Hypothesis(i,"shift",confidence=.4,source="rule",suggested_tools=("test_counterfactual",),factor="illumination"),
                Hypothesis(i,"mixture",confidence=.3,source="rule",suggested_tools=("test_mixture",)),
            ])
        self.belief.update_semantic(hypotheses)
        if cfg.use_memory:
            self.memory.candidates[i] = [h.candidate_name for h in hypotheses.hypotheses if h.candidate_name]
        self.planned[i] = hypotheses
        return hypotheses

    def _rank(self, i):
        entropy = 1.-float(np.max(self.belief.weights[i]))
        conflict = self.belief.get_conflict(i) if self.config.agent.use_conflict else 0.
        suggested = .30 if conflict >= self.config.agent.conflict_threshold else 0.
        diversity = .16 if i not in self.done else 0.
        return .65*self.novelty[i]+.35*entropy+conflict*.35+suggested+diversity-.12*len(self.history[i])

    def _neighbor(self,i):
        neighbors = self.tools.inspect_neighbors(i).structured["embedding"]
        if not neighbors:
            return None
        preferred = [j for j in neighbors if self.memory.assignments[j] != self.memory.assignments[i]]
        return (preferred or neighbors)[0]

    def _cost(self,kind):
        return float(self.config.agent.costs.get(kind,self.config.agent.costs["tool"] if kind in self.tools.registry else 0.))

    def _legal(self, action):
        if action.type == "stop":
            return True
        i,j,kind = action.region,action.other,action.type
        if i not in self.history or action.key() in self.executed:
            return False
        if kind in {"label","relation","attribute"}:
            if kind == "label" and i in self.memory.anchors:
                return False
            if self.config.agent.label_only and kind != "label":
                return False
            if action.cost > self.expert.remaining+1e-9 or (self.expert.remaining <= 0 and action.cost > 0):
                return False
            if kind == "relation" and (j not in self.history or i == j or
                    (i in self.memory.anchors and j in self.memory.anchors) or
                    frozenset((i,j)) in self.belief.relations):
                return False
        if kind in {"compare_spectra","merge_clusters"} and (j not in self.history or i == j):
            return False
        if kind in {"test_mixture","test_counterfactual"} and not self.config.agent.use_physics:
            return False
        return kind in ACTIONS

    def _make(self,kind,i,j=None,factor=None,suggested=0.,class_id=None):
        label = (class_id if class_id is not None else self.predictions[i]) if kind == "test_counterfactual" else None
        return Action(kind,i,j,factor,label,self._cost(kind),suggested)

    def get_candidate_actions(self):
        if self.method in {"hypercasr","gcd","prism"} or self.t >= self.config.agent.max_steps:
            return [Action("stop")]
        free = [i for i in self.pool if i not in self.memory.anchors]
        count = self.config.agent.shortlist
        if self.method in {"agcd","stitched"}:
            strategy = StitchedBaseline() if self.method == "stitched" else AGCDBaseline()
            prior = [answer.region for answer in self.expert.history if answer.type == "label"]
            chosen = strategy.select_samples(count,free,self.features,self.novelty,self.probabilities,prior)
            actions = [self._make("label",i,suggested=1/(1+rank)) for rank,i in enumerate(chosen)]
            return [a for a in actions if self._legal(a)] or [Action("stop")]
        if not free:
            return [Action("stop")]
        # Retain a full candidate shortlist without executing model calls for every scene region.
        ranked = sorted(free,key=lambda i:(self._rank(i),-i),reverse=True)
        pending = [i for i in ranked if self.history[i] and i not in self.done]
        picked = pending[:max(1,count//2)]
        picked.extend(i for i in ranked if i not in picked and i not in self.done)
        if not picked:
            picked = ranked
        picked = picked[:count]
        actions = []
        for i in picked:
            proposals = self.plan(i).hypotheses
            confidence = {kind:max((hyp.confidence for hyp in proposals if kind in hyp.suggested_tools), default=0.)
                          for kind in ACTIONS}
            factor = next((hyp.factor for hyp in sorted(proposals,key=lambda h:h.confidence,reverse=True)
                           if hyp.factor),"illumination")
            j = self._neighbor(i)
            for kind in self.tools.registry:
                actions.append(self._make(kind,i,j if kind == "compare_spectra" else None,
                                          factor if kind == "test_counterfactual" else None,confidence[kind]))
            actions.extend(self._make(kind,i,j if kind == "relation" else None,suggested=confidence[kind])
                           for kind in ("label","relation","attribute"))
            target = self.memory.assignments[i]
            if j is not None and self.memory.assignments[j] != target and target.startswith("u:"):
                evidence = next((x for x in self.history[i] if x.tool == "compare_spectra" and
                                 x.available and x.structured.get("other") == j),None)
                if evidence and evidence.structured["sam"] < .09 and evidence.structured["correlation"] > .93:
                    actions.append(self._make("merge_clusters",i,j,suggested=.65))
            disputed = any(x.tool in {"test_counterfactual","test_mixture"} and x.available and
                            x.structured.get("explained") for x in self.history[i])
            if disputed and target.startswith("u:"):
                actions.append(self._make("split_cluster",i,suggested=.45))
        return [action for action in actions if self._legal(action)] + [Action("stop")]

    def action_vector(self,a):
        state = self.observe()
        i = a.region
        flags = [float(a.type==kind) for kind in ACTIONS]
        context = [state["budget_fraction"],self.t/max(1,self.config.agent.max_steps),
                   state["unresolved_fraction"],state["candidate_count"]/(len(self.pool)+1),
                   state["mean_novelty"],a.cost,a.suggested]
        if i is None:
            local = [0.]*(len(KINDS)+7)
        else:
            j = a.other
            f = self.features[i]
            distance = float(np.linalg.norm(f-self.features[j])) if j is not None else 0.
            local = [*self.belief.weights[i],self.novelty[i],self.belief.get_conflict(i)
                     if self.config.agent.use_conflict else 0.,1.-float(max(self.probabilities[i])),
                     min(1,len(self.history[i])/8),float(self.memory.assignments[i].startswith("u:")),
                     distance,float(i in self.memory.anchors)]
        return np.asarray(flags+context+local,dtype=np.float32)

    def _apply_tool(self,result):
        self.tool_calls += 1
        self.tool_spend += result.cost
        i = result.region_id
        self.history[i].append(result)
        self.belief.update_with_tool(result)
        if self.config.lmm.input_mode == "full":
            self.planned.pop(i,None)
        if result.available and result.structured.get("explained") and i not in self.memory.anchors:
            if result.tool == "test_counterfactual":
                self.memory.move({i},f"k:{self.predictions[i]}")
            elif result.tool == "test_mixture":
                self.memory.move({i},"?")

    def _stitched_inspection(self,i):
        hypotheses = self.plan(i).hypotheses
        kinds = ("test_mixture","test_counterfactual","search_spectral_library","compare_spectra","retrieve_knowledge")
        ranked = sorted(kinds,key=lambda kind:max((h.confidence for h in hypotheses if kind in h.suggested_tools),default=0.),
                        reverse=True)
        factor = next((h.factor for h in hypotheses if h.factor),"illumination")
        used = []
        for kind in ranked:
            a = self._make(kind,i,self._neighbor(i) if kind=="compare_spectra" else None,
                           factor=factor if kind=="test_counterfactual" else None)
            if not self._legal(a):
                continue
            self.executed.add(a.key())
            params = {"class_id":a.class_id,"factor":a.factor} if a.factor else (
                {"other":a.other} if a.type == "compare_spectra" else {})
            evidence = self.tools.execute(kind,i,**params)
            self._apply_tool(evidence)
            used.append(evidence.serializable())
            if len(used) == 3:
                break
        self.plan(i)
        return used

    def step(self,action: Action):
        if not self._legal(action):
            raise ValueError(f"Illegal action: {action}")
        pre = self.reward(self) if self.reward is not None and action.type != "stop" else None
        i,j,kind = action.region,action.other,action.type
        self.executed.add(action.key())
        self.t += 1
        outcome = {}
        expert_cost, tool_cost = 0., 0.
        if kind in {"label","relation","attribute"}:
            if self.method == "stitched":
                before = self.tool_spend
                stitched_tools = self._stitched_inspection(i)
                tool_cost = self.tool_spend-before
            answer = self.expert.query(kind,i,j)
            expert_cost = answer.cost
            self.belief.update_with_expert(answer,set(self.initial_labels.values()))
            self.memory.expert_update(answer)
            alignment = self.memory.align_expert_votes() if answer.label is not None else []
            self.planned.pop(i,None)
            self.done.add(i)
            outcome = asdict(answer)
            outcome["stable_alignment"] = alignment
            outcome["question"] = {"label":f"What is the class of region {i}?",
                                   "relation":f"Do regions {i} and {j} represent the same class?",
                                   "attribute":f"Which measured diagnostic attributes are available for region {i}?"}[kind]
            if self.method == "stitched":
                outcome["fixed_selection_tools"] = stitched_tools
        elif kind in self.tools.registry:
            params = {}
            if kind == "test_counterfactual":
                params.update(class_id=action.class_id,factor=action.factor)
            if kind == "compare_spectra":
                params["other"] = j
            result = self.tools.execute(kind,i,**params)
            self._apply_tool(result)
            tool_cost = result.cost
            outcome = result.serializable()
        elif kind == "merge_clusters":
            outcome = {"changed":self.memory.merge(i,j)}
            if outcome["changed"]:
                self.belief.sources[i].append("verified_pair_merge")
        elif kind == "split_cluster":
            outcome = {"changed":self.memory.split(i)}
            if outcome["changed"]:
                self.belief.sources[i].append("evidence_conditioned_split")
        self.refresh()
        weights = self.config.reward_weights
        r = 0. if pre is None else self.reward(self)-pre-weights["expert"]*expert_cost-weights["tool"]*tool_cost
        finished = kind == "stop" or self.t >= self.config.agent.max_steps
        return self.observe(),r,finished,{"outcome":outcome,"expert_cost":expert_cost,"tool_cost":tool_cost}
