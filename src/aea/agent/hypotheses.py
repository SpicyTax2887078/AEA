"""Common hypothesis and action representations."""

from dataclasses import dataclass, field
from enum import Enum


class Kind(str, Enum):
    KNOWN = "known"
    NEW = "new"
    SHIFT = "shift"
    MIXTURE = "mixture"
    UNRESOLVED = "unresolved"


KINDS = tuple(value.value for value in Kind)
ACTIONS = ("inspect_region", "extract_spectrum", "analyze_bands", "search_spectral_library",
           "compare_spectra", "test_mixture", "test_counterfactual", "retrieve_knowledge",
           "inspect_neighbors", "label", "relation", "attribute", "merge_clusters", "split_cluster", "stop")


@dataclass
class Hypothesis:
    region_id: int
    type: str
    candidate_name: str | None = None
    confidence: float = .5
    evidence: tuple[str, ...] = ()
    source: str = "lmm"
    rationale: str = ""
    suggested_tools: tuple[str, ...] = ()
    factor: str | None = None
    class_id: int | None = None
    class_ids: tuple[int, ...] = ()


@dataclass
class HypothesisSet:
    region_id: int
    hypotheses: list[Hypothesis] = field(default_factory=list)
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class Action:
    type: str
    region: int | None = None
    other: int | None = None
    factor: str | None = None
    class_id: int | None = None
    cost: float = 0.
    suggested: float = 0.
    class_ids: tuple[int, ...] = ()

    def key(self) -> tuple:
        key = (self.type, self.region, self.other, self.factor, self.class_id)
        return (*key, tuple(sorted(self.class_ids))) if self.class_ids else key
