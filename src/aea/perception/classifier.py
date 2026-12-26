"""Known-class classifier and a single-class fallback."""

import numpy as np
from sklearn.linear_model import LogisticRegression


class KnownClassifier:
    def fit(self, features, labels):
        self.classes = np.unique(labels)
        self.head = LogisticRegression(max_iter=500).fit(features, labels) if len(self.classes) > 1 else None
        return self

    def predict_proba(self, features):
        return self.head.predict_proba(features) if self.head is not None else np.ones((len(features), 1))
