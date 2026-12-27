"""Validated YAML configuration."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class SplitConfig:
    name: str = "synthetic"
    root: str = "."
    cube: str = ""
    gt: str = ""
    known_classes: list[int] = field(default_factory=lambda: [1, 2, 3])
    unknown_classes: list[int] = field(default_factory=lambda: [4, 5])
    labeled_per_class: int = 16
    unlabeled_ratio: float = 0.7
    seed: int | None = None
    region_method: str = "grid"
    region_size: int = 6
    block_size: int = 12
    max_pool: int | None = None
    pca_dim: int = 24
    spectral_library: str = "data/spectral_library"
    knowledge_base: str = "data/knowledge_base.json"
    class_names: str | None = None
    expert_attributes: str | None = None
    diagnostic_shift: bool = False
    wavelengths_nm: list[float] | None = None
    diagnostic_mixture: bool = False

    def __post_init__(self) -> None:
        known, unknown = set(self.known_classes), set(self.unknown_classes)
        if not known or not unknown or known & unknown or min(known | unknown) < 1:
            raise ValueError("Known and unknown classes must be nonempty, positive and disjoint")
        if len(known) != len(self.known_classes) or len(unknown) != len(self.unknown_classes):
            raise ValueError("Class IDs must be unique within each split")
        if not 0 < self.unlabeled_ratio < 1 or min(self.labeled_per_class, self.region_size, self.pca_dim) < 1:
            raise ValueError("Invalid split ratio, label count, region size or PCA dimension")
        if self.block_size < self.region_size or (self.max_pool is not None and self.max_pool < 1):
            raise ValueError("Invalid split block or pool size")
        if self.region_method not in {"grid", "slic"}:
            raise ValueError("Unknown region method")


@dataclass
class ModelConfig:
    encoder: str = "pca"
    embedding_dim: int = 24
    epochs: int = 30
    batch_size: int = 64
    lr: float = 0.001
    clustering: str = "dpmeans"
    cluster_radius: float = 0.45
    unknown_threshold: float = 0.53
    unknown_separation: str = "auto"
    evt_tail_quantile: float = 0.9
    evt_significance: float = 0.05
    gmm_min_pool: int = 100
    gmm_min_component_weight: float = 0.05
    gmm_min_gap: float = 0.05
    cluster_k: int | None = None
    device: str = "cpu"
    cluster_merge_factor: float = 0.0
    cluster_min_support: int = 1
    cluster_assignment_radius: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.cluster_merge_factor < float("inf") or self.cluster_min_support < 1:
            raise ValueError("Invalid candidate cluster refinement parameters")
        if self.cluster_assignment_radius is not None and not 0 < self.cluster_assignment_radius < float("inf"):
            raise ValueError("cluster_assignment_radius must be finite and positive")
        if self.unknown_separation not in {"fixed", "evt", "prism", "gmm", "auto"}:
            raise ValueError("unknown_separation must be fixed, evt, prism, gmm or auto")
        if not 0 < self.evt_tail_quantile < 1 or not 0 < self.evt_significance < 0.5:
            raise ValueError("Invalid EVT calibration parameters")
        if self.gmm_min_pool < 4 or self.gmm_min_component_weight <= 0 or self.gmm_min_gap < 0:
            raise ValueError("Invalid PRISM GMM calibration parameters")


@dataclass
class LMMConfig:
    backend: str = "mock"
    hf_home: str | None = None
    max_new_tokens: int = 512
    temperature: float = 0.0
    fallback: bool = True
    input_mode: str = "full"
    log: bool = False


@dataclass
class AgentConfig:
    budget: float = 10.0
    costs: dict[str, float] = field(default_factory=lambda: {
        "label": 1.0, "relation": 2.0, "attribute": 1.0, "tool": 0.05,
    })
    policy: str = "heuristic"
    conflict_threshold: float = 0.5
    max_steps: int = 40
    shortlist: int = 4
    use_lmm: bool = True
    use_conflict: bool = True
    use_physics: bool = True
    use_memory: bool = True
    label_only: bool = False
    charge_unavailable_attribute: bool = False
    charge_unavailable_answers: bool = False
    max_empty_expert_queries: int = 20
    min_new_support: int = 2
    min_evidence_score: float = 0.10
    tool_budget: float | None = None

    def __post_init__(self) -> None:
        if self.budget < 0 or self.max_steps < 0 or self.shortlist < 1 or self.min_new_support < 1:
            raise ValueError("Invalid budget or episode size")
        if not 0 <= self.min_evidence_score < float("inf"):
            raise ValueError("min_evidence_score must be finite and nonnegative")
        if self.tool_budget is not None and not 0 <= self.tool_budget < float("inf"):
            raise ValueError("tool_budget must be finite and nonnegative")
        if self.max_empty_expert_queries < 0:
            raise ValueError("max_empty_expert_queries must be nonnegative")
        if set(self.costs) != {"label", "relation", "attribute", "tool"}:
            raise ValueError("Expected costs for label, relation, attribute and tool")
        if any(not 0 <= x < float("inf") for x in self.costs.values()):
            raise ValueError("Costs must be finite and nonnegative")


@dataclass
class RLConfig:
    episodes: int = 40
    gamma: float = 0.95
    lr: float = 0.001
    epsilon: float = 0.15
    train_config: str | None = None
    checkpoint: str | None = None
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "discovery": 1., "cluster": .5, "semantic": .25, "known": .5, "expert": .04, "tool": .02,
    })


@dataclass
class EvalConfig:
    seeds: list[int] = field(default_factory=lambda: [42])
    budget_levels: list[float] = field(default_factory=lambda: [0, 5, 10, 20, 40, 80])
    output_dir: str = "outputs/aea"


@dataclass
class Config:
    project: str = "aea_hsi"
    seed: int = 42
    data: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lmm: LMMConfig = field(default_factory=LMMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def read_config(path: str | Path, ancestors: tuple[Path, ...] = ()) -> dict:
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError(f"Cyclic configuration inheritance: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = values.pop("extends", None)
    return _merge(read_config(path.parent / parent, (*ancestors, path)), values) if parent else values


def load_config(path: str | Path, override: str | Path | None = None) -> Config:
    values = read_config(path)
    if override:
        values = _merge(values, read_config(override))
    sections = {"data": SplitConfig, "model": ModelConfig, "lmm": LMMConfig,
                "agent": AgentConfig, "rl": RLConfig, "eval": EvalConfig}
    return Config(**{key: sections[key](**value) if key in sections else value for key, value in values.items()})
