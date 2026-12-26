"""Train spectral-spatial features on labeled training regions."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from aea.config import ModelConfig
from aea.data.regions import Region


class SpectralSpatialEncoder:
    def __init__(self, config: ModelConfig, pca_dim: int, seed: int):
        self.config, self.pca_dim, self.seed = config, pca_dim, seed
        self.scaler = StandardScaler()
        self.pca = None
        self.network = None

    def _input(self, regions: list[Region]) -> tuple[np.ndarray, np.ndarray]:
        spectra = np.stack([region.spectrum for region in regions])
        spread = np.stack([region.std for region in regions])
        spatial = np.column_stack((spread.mean(1), spread.max(1), np.log1p([r.area for r in regions])))
        return spectra, spatial

    def fit(self, regions: list[Region], targets: np.ndarray) -> "SpectralSpatialEncoder":
        spectra, spatial = self._input(regions)
        features = np.column_stack((spectra, spatial))
        features = self.scaler.fit_transform(features).astype(np.float32)
        if self.config.encoder == "pca":
            size = min(max(1, len(features)-1), features.shape[1], self.pca_dim, self.config.embedding_dim)
            self.pca = PCA(n_components=size, svd_solver="full").fit(features)
            return self
        if self.config.encoder != "spectral_cnn":
            raise ValueError(f"Unknown encoder: {self.config.encoder}")
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        device = torch.device(self.config.device)
        bands, context = spectra.shape[1], spatial.shape[1]

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(nn.Conv1d(1, 16, 7, padding=3), nn.GELU(),
                                          nn.Conv1d(16, 24, 5, padding=2), nn.GELU(),
                                          nn.AdaptiveAvgPool1d(8), nn.Flatten())
                self.embedding = nn.Linear(24*8+context, self_outer.config.embedding_dim)
                self.head = nn.Linear(self_outer.config.embedding_dim, len(np.unique(targets)))

            def forward(self, x):
                spectral = self.conv(x[:, None, :bands])
                z = self.embedding(torch.cat((spectral, x[:, bands:]), dim=1))
                return z, self.head(z)

        self_outer = self
        self.network = Network().to(device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.config.lr)
        values = torch.from_numpy(features).to(device)
        labels = torch.as_tensor(np.unique(targets, return_inverse=True)[1], dtype=torch.long, device=device)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.config.epochs):
            order = rng.permutation(len(values))
            for start in range(0, len(order), self.config.batch_size):
                batch = torch.as_tensor(order[start:start+self.config.batch_size], device=device)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(self.network(values[batch])[1], labels[batch])
                loss.backward()
                optimizer.step()
        self.network.eval()
        return self

    def transform(self, regions: list[Region]) -> np.ndarray:
        spectra, spatial = self._input(regions)
        values = self.scaler.transform(np.column_stack((spectra, spatial))).astype(np.float32)
        if self.pca is not None:
            values = self.pca.transform(values)
        else:
            import torch
            with torch.inference_mode():
                device = next(self.network.parameters()).device
                values = np.concatenate([self.network(torch.from_numpy(batch).to(device))[0].cpu().numpy()
                                         for batch in np.array_split(values, max(1, (len(values)+511)//512))])
        return normalize(values)
