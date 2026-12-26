"""Policy implementations operating only on public environment state."""

import numpy as np


class RandomPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def select(self, env, actions):
        available = [a for a in actions if a.type != "stop"] or actions
        return available[int(self.rng.integers(len(available)))]


class HeuristicPolicy:
    def select(self, env, actions):
        cfg = env.config.agent

        def score(a):
            if a.type == "stop":
                return 0.
            i = a.region
            if env.method in {"agcd","stitched"}:
                return a.suggested
            h = env.belief.weights[i]
            novelty = env.novelty[i]
            uncertainty = 1.-float(max(h))
            conflict = env.belief.get_conflict(i) if cfg.use_conflict else uncertainty
            uncertainty_gain = (.18*conflict+.16*uncertainty+.10*novelty)
            observations = len(env.history[i])
            if a.type in {"label","relation","attribute"}:
                support = [item for item in env.history[i] if item.available and item.tool in
                           {"test_counterfactual","test_mixture","compare_spectra","search_spectral_library"}]
                if a.type=="attribute" and (not a.suggested or not support):
                    return -.1
                remaining_conflict = cfg.use_conflict and conflict >= cfg.conflict_threshold
                if remaining_conflict and observations < 2:
                    return -.1
                utility = {"label":.50,"relation":.63,"attribute":.18}[a.type]
                if a.type == "relation" and a.other in env.memory.anchors:
                    utility += .18
                explained = any(item.structured.get("explained") for item in support)
                if explained and not remaining_conflict:
                    utility *= .65
                priority = min(1.,.20+.52*bool(support)+.18*observations)
                return (utility+.16*a.suggested+uncertainty_gain)*priority/np.sqrt(.45+a.cost)
            utilities = {"test_counterfactual":.26,"test_mixture":.24,"compare_spectra":.19,
                         "search_spectral_library":.18,"retrieve_knowledge":.13,"inspect_neighbors":.14,
                         "analyze_bands":.14,"inspect_region":.11,"extract_spectrum":.10,
                         "split_cluster":.21,"merge_clusters":.35}
            return (utilities.get(a.type,.05)+uncertainty_gain+.16*a.suggested)/(
                1.+.8*a.cost+.36*observations) - .035*observations

        return max(actions,key=score)


class LMMPolicy(HeuristicPolicy):
    def select(self, env, actions):
        supported = [a for a in actions if a.suggested > 0]
        return max(supported,key=lambda a:(a.suggested,-a.cost)) if supported else super().select(env,actions)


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
