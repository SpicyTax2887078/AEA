"""Lightweight protocol baselines sharing the same perception backbone."""

from dataclasses import dataclass

import numpy as np

from .autoencoder import Reconstruction
from .classifier import KnownClassifier
from .clustering import cluster


@dataclass(frozen=True)
class HyperCASRBaseline:
    classifier: KnownClassifier
    reconstruction: Reconstruction
    threshold: float

    def inspect(self, features):
        probabilities = self.classifier.predict_proba(features)
        novelty = self.reconstruction.score(features)
        return self.classifier.classes[probabilities.argmax(1)], novelty, probabilities

    def predict(self, features):
        ids, scores, _ = self.inspect(features)
        return np.where(scores >= self.threshold, 0, ids)


@dataclass(frozen=True)
class HSIGCDBaseline:
    method: str = "dpmeans"
    radius: float = .45
    k: int | None = None
    seed: int = 42

    def discover(self, features):
        return cluster(features, self.method, self.radius, self.k, self.seed)


class AGCDBaseline:
    def select_samples(self, budget, ids, embeddings, novelty, probabilities, previous=()):
        selected = list(previous)
        result = []
        remaining = set(ids)-set(previous)
        while remaining and len(result) < int(budget):
            def priority(i):
                diversity = min((np.linalg.norm(embeddings[i]-embeddings[j])/2 for j in selected), default=.5)
                information = 1.-float(max(probabilities[i]))
                return .50*novelty[i]+.25*information+.25*diversity, -i
            next_id = max(remaining, key=priority)
            selected.append(next_id)
            result.append(next_id)
            remaining.remove(next_id)
        return result


class StitchedBaseline(AGCDBaseline):
    """The stitched environment keeps planning/tools fixed and learns only sample choice."""
