"""Class-conditioned prototype/subspace reconstruction and unknown scoring."""

import numpy as np


class Reconstruction:
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "Reconstruction":
        self.models = []
        for label in np.unique(labels):
            sample = features[labels == label]
            center = sample.mean(0)
            _, _, basis = np.linalg.svd(sample-center, full_matrices=False)
            rank = min(3, (len(sample)-1)//2)
            self.models.append((center, basis[:rank]))
        calibration = self.errors(features).min(1)
        self.scale = max(float(np.quantile(calibration, .9)), .10)
        return self

    def errors(self, features: np.ndarray) -> np.ndarray:
        output = []
        for center, basis in self.models:
            delta = features-center
            residual = delta-(delta@basis.T)@basis
            output.append(np.sqrt((residual**2).sum(1)+.25*(delta**2).sum(1)))
        return np.column_stack(output)

    def score(self, features: np.ndarray) -> np.ndarray:
        error = self.errors(features).min(1)
        return error/(error+self.scale)


def softmax_unknown(probabilities: np.ndarray) -> np.ndarray:
    return 1.-probabilities.max(1)
