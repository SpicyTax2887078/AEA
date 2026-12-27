"""Policy implementations operating only on public environment state."""

from dataclasses import asdict

import numpy as np


class RandomPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def select(self, env, actions):
        available = [a for a in actions if a.type != "stop"] or actions
        return available[int(self.rng.integers(len(available)))]


class HeuristicPolicy:
    """Rank actions by a local approximation of expected evidence gain per cost."""

    def select(self, env, actions):
        self.action_scores = [{"action": asdict(action), **self.score(env, action)} for action in actions]
        index = max(range(len(actions)), key=lambda i: (
            self.action_scores[i]["score"], actions[i].type == "stop",
        ))
        score = self.action_scores[index]
        self.selection_reason = score["reason"]
        return actions[index]

    def score(self, env, action):
        cfg = env.config.agent
        kind, region = action.type, action.region
        if kind == "stop":
            return {"score": cfg.min_evidence_score, "reason": "no_action_above_gain_floor"}
        if env.method in {"agcd", "stitched"}:
            return {"score": action.suggested, "reason": "baseline_sample_priority"}

        known, novel, shift, mixture, unresolved = env.belief.weights[region]
        uncertainty = 1. - max(known, novel, shift, mixture, unresolved)
        conflict = env.belief.get_conflict(region) if cfg.use_conflict else 0.
        novelty = env.novelty[region]
        history = env.history[region]
        repeats = sum(item.tool == kind for item in history)
        explained = any(item.available and item.structured.get("explained") for item in history)
        target = env.memory.assignments[region]
        supporting = [item for item in history if item.available and item.tool in {
            "test_counterfactual", "test_mixture", "compare_spectra", "search_spectral_library",
        }]
        support = env.prototypes.get(target, (None, ()))[1]
        concentration = 1.
        coverage = 1.
        readiness = 1.
        rationale = kind

        if kind in {"label", "relation", "attribute"}:
            gain = .42 + .28 * uncertainty + .28 * novelty
            readiness = min(1., .32 + .42 * bool(supporting) + .18 * len(history))
            if kind == "label":
                gain *= 1. + min(.30, .06 * len(support))
            elif kind == "relation":
                confirmed = action.other in env.expert_annotated_regions
                cross_group = target != env.memory.assignments[action.other]
                gain *= (.70 + .25 * confirmed + .25 * cross_group)
                readiness /= 1. + .50 * env.relation_empty_endpoints[action.other]
            else:
                readiness *= float(bool(action.suggested and supporting))
            rationale = "resolve_label_or_constraint"
        else:
            # For a binary distinction, 4*p*q is largest when both alternatives are plausible.
            shift_ambiguity = 4. * shift * (novel + unresolved)
            mixture_ambiguity = 4. * mixture * (novel + unresolved)
            gains = {
                "test_counterfactual": .08 + .82 * shift_ambiguity,
                "test_mixture": .08 + .82 * mixture_ambiguity,
                "compare_spectra": .10 + .21 * uncertainty + .08 * bool(support),
                "search_spectral_library": (.035 + .16 * novel) * bool(env.tools.library.entries),
                "retrieve_knowledge": (.04 + .14 * conflict) * bool(env.tools.knowledge.entries),
                "inspect_neighbors": .07 + .11 * uncertainty,
                "analyze_bands": .05, "inspect_region": .04, "extract_spectrum": .04,
                "split_cluster": .21, "merge_clusters": .36,
            }
            gain = gains[kind]
            if kind in env.tools.registry:
                concentration = 1. / (1. + 2.5 * env.recent_tools.count(kind) / max(4, len(env.recent_tools)))
                if kind == "search_spectral_library":
                    hits = sum(any(item.tool == kind for item in env.history[i]) for i in support)
                    coverage = 1. / (1. + hits)
            if env.config.agent.use_lmm and env.builder.mode in {
                "full", "rgb_fc_spectrum_attrs", "rgb_fc_spectrum",
            } and (kind in {"inspect_region", "extract_spectrum"} or (
                    kind == "analyze_bands" and env.builder.mode != "rgb_fc_spectrum")):
                readiness = .20
                rationale = "already_in_observation"
            if cfg.use_lmm and (kind == "inspect_region" or
                                (kind == "inspect_neighbors" and env.builder.mode == "full")):
                readiness = .20
                rationale = "already_in_observation"
        if explained and kind not in {"split_cluster", "merge_clusters"}:
            readiness *= .50
        repeat_discount = 1. / (1. + .24 * len(history) + 1.45 * repeats)
        # A fixed decision overhead applies to free actions as well.
        effective_cost = .65 + action.cost
        recommendation = .035 * action.suggested if gain > 0. else 0.
        result = ((gain + recommendation) * readiness * repeat_discount *
                  concentration * coverage / effective_cost)
        return {
            "score": float(result), "reason": rationale, "gain": float(gain),
            "recommendation": recommendation, "readiness": float(readiness),
            "repeat_discount": repeat_discount, "recent_tool_discount": concentration,
            "cluster_coverage_discount": coverage, "effective_cost": effective_cost,
            "uncertainty": float(uncertainty), "conflict": float(conflict),
        }


class LMMPolicy(HeuristicPolicy):
    def select(self, env, actions):
        supported = [a for a in actions if a.suggested > 0]
        if not supported:
            return super().select(env, actions)
        self.action_scores = [{"action": asdict(a), "score": a.suggested, "tie_break_cost": a.cost,
                               "reason": "lmm_recommendation"} for a in supported]
        self.selection_reason = "lmm_recommendation"
        return max(supported, key=lambda a: (a.suggested, -a.cost))


class RLPolicy:
    def __init__(self, model, epsilon: float, seed: int):
        self.model,self.epsilon = model,epsilon
        self.rng = np.random.default_rng(seed)

    def select(self, env, actions):
        if self.rng.random() < self.epsilon:
            available = [a for a in actions if a.type != "stop"] or actions
            return available[int(self.rng.integers(len(available)))]
        q = self.model.predict(np.stack([env.action_vector(a) for a in actions]))
        return actions[int(np.argmax(q))]
