"""A simulated expert with a single budgeted query interface."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExpertAnswer:
    type: str
    region: int
    other: int | None = None
    label: int | None = None
    relation: str | None = None
    name: str | None = None
    attributes: dict = field(default_factory=dict)
    cost: float = 0.
    available: bool = False
    reason: str | None = None


class SimulatedExpert:
    def __init__(self, labels, budget, costs, permitted, names=None, attributes=None,
                 charge_missing_attribute=False):
        self.__labels = dict(labels)
        self.__names = names or {}
        self.__attributes = attributes or {}
        self.__permitted = frozenset(permitted)
        self.costs = dict(costs)
        self.initial_budget = float(budget)
        self.remaining = float(budget)
        self.charge_missing_attribute = charge_missing_attribute
        self.history: list[ExpertAnswer] = []

    def reset(self) -> None:
        self.remaining = self.initial_budget
        self.history.clear()

    def query(self, kind: str, region: int, other: int | None = None) -> ExpertAnswer:
        if kind not in ("label","relation","attribute") or region not in self.__permitted:
            return ExpertAnswer(kind, region, other, reason="Query outside the allowed pool")
        if kind == "relation" and (other == region or other not in self.__permitted):
            return ExpertAnswer(kind, region, other, reason="Relation requires two eligible regions")
        cost = self.costs[kind]
        if cost > self.remaining+1e-9:
            return ExpertAnswer(kind, region, other, reason="Insufficient expert budget")
        label = self.__labels.get(region)
        other_label = self.__labels.get(other)
        if kind == "label":
            answer = ExpertAnswer(kind, region, label=label, name=self.__names.get(label), cost=cost,
                                  available=label is not None, reason=None if label else "Region has no available annotation")
        elif kind == "relation":
            relation = ("same" if label == other_label else "different") if label and other_label else None
            answer = ExpertAnswer(kind, region, other, relation=relation, cost=cost,
                                  available=relation is not None, reason=None if relation else "Pair has incomplete annotation")
        else:
            attributes = self.__attributes.get(label, {})
            answer = ExpertAnswer(kind, region, attributes=attributes,
                                  cost=cost if attributes or self.charge_missing_attribute else 0.,
                                  available=bool(attributes), reason=None if attributes else "No measured attributes")
        self.remaining = max(0., self.remaining-answer.cost)
        self.history.append(answer)
        return answer
