"""Local decision scores and immutable expert label/relationship constraints."""

import numpy as np

from .conflict import distribution, semantic_spectral_conflict
from .hypotheses import KINDS, HypothesisSet


class BeliefState:
    def __init__(self):
        self.spectral = {}
        self.semantic = {}
        self.weights = {}
        self.anchors = {}
        self.relations = {}
        self.sources = {}

    def register(self, region: int, novelty: float, uncertainty: float) -> None:
        self.spectral[region] = distribution([max(.02,1-novelty), novelty*.70, novelty*.16,
                                              novelty*.10, .06+uncertainty*.12])
        self.weights[region] = self.spectral[region].copy()
        self.sources[region] = ["known_class_reconstruction"]

    def update_semantic(self, hypotheses: HypothesisSet):
        self.semantic[hypotheses.region_id] = distribution([
            .03+max((item.confidence for item in hypotheses.hypotheses if item.type == key), default=0)
            for key in KINDS
        ])
        # Model judgment is not multiplied as an independent observation.
        if hypotheses.region_id not in self.anchors and len(self.sources[hypotheses.region_id]) == 1:
            i = hypotheses.region_id
            self.weights[i] = .78*self.spectral[i]+.22*self.semantic[i]

    def get_conflict(self, i):
        return semantic_spectral_conflict(self.semantic[i], self.spectral[i]) if i in self.semantic else 0.

    def update_with_tool(self, obs):
        i = obs.region_id
        if not obs.available or i not in self.weights:
            return
        self.sources[i].append(obs.tool)
        if i in self.anchors:
            return
        changes = np.ones(len(KINDS))
        if obs.tool in {"test_mixture","test_counterfactual"}:
            target = "mixture" if obs.tool == "test_mixture" else "shift"
            changes[KINDS.index(target)] = 3.5 if obs.structured.get("explained") else .70
            if obs.structured.get("explained"):
                changes[KINDS.index("new")] = .68
        elif obs.tool == "compare_spectra" and obs.structured["sam"] < .12:
            changes[KINDS.index("known")] = 1.20
            changes[KINDS.index("shift")] = 1.15
        elif obs.tool == "search_spectral_library":
            # Library matches are weak evidence: only a close, well-covered
            # material match mildly shifts belief away from "new".
            matches = obs.structured.get("matches", []) or []
            if matches:
                best = min(float(m.get("sam", 1.0)) for m in matches)
                coverage = max(float(m.get("coverage", 0.0)) for m in matches)
                if best < .25 and coverage >= .7:
                    changes[KINDS.index("known")] = 1.05
                    changes[KINDS.index("shift")] = 1.03
                    changes[KINDS.index("new")] = 0.95
        self.spectral[i] = distribution(self.spectral[i]*changes)
        self.weights[i] = (.78*self.spectral[i]+.22*self.semantic[i] if i in self.semantic else self.spectral[i].copy())

    def update_with_expert(self, answer, known_classes):
        if not answer.available:
            return
        self.sources[answer.region].append(f"expert:{answer.type}")
        if answer.label is not None:
            label = self.anchors.setdefault(answer.region, answer.label)
            if label != answer.label:
                raise ValueError("Expert anchor contradicts its previous label")
            self.weights[answer.region] = np.eye(len(KINDS))[0 if label in known_classes else 1]
        if answer.relation:
            self.relations[frozenset((answer.region, answer.other))] = answer.relation
