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
                 charge_missing_attribute=False, charge_unavailable_answers=False,
                 max_empty_queries=20):
        self.__labels = dict(labels)
        self.__names = names or {}
        self.__attributes = attributes or {}
        self.__permitted = frozenset(permitted)
        self.costs = dict(costs)
        self.initial_budget = float(budget)
        self.remaining = float(budget)
        self.charge_missing_attribute = charge_missing_attribute
        self.charge_unavailable_answers = bool(charge_unavailable_answers)
        self.max_empty_queries = max(0, int(max_empty_queries))
        self.history: list[ExpertAnswer] = []
        self.attempts = 0
        self.empty_answers = 0
        self.valid_answers = 0
        self.charged_cost = 0.0
        self.empty_cost_saved = 0.0

    def reset(self) -> None:
        self.remaining = self.initial_budget
        self.history.clear()
        self.attempts = 0
        self.empty_answers = 0
        self.valid_answers = 0
        self.charged_cost = 0.0
        self.empty_cost_saved = 0.0

    def query(self, kind: str, region: int, other: int | None = None) -> ExpertAnswer:
        if kind not in ("label","relation","attribute") or region not in self.__permitted:
            return ExpertAnswer(kind, region, other, reason="Query outside the allowed pool")
        if kind == "relation" and (other == region or other not in self.__permitted):
            return ExpertAnswer(kind, region, other, reason="Relation requires two eligible regions")
        if not self.charge_unavailable_answers and self.empty_answers >= self.max_empty_queries:
            # Do not let free empty answers exhaust a run indefinitely.
            if kind in ("label", "relation") and (self.__labels.get(region) is None or
                                                   (kind == "relation" and self.__labels.get(other) is None)):
                return ExpertAnswer(kind, region, other, reason="Empty expert query limit reached")
        cost = self.costs[kind]
        label = self.__labels.get(region)
        other_label = self.__labels.get(other)
        if kind == "label":
            available = label is not None
            reason = None if available else "Region has no available annotation"
            if available and cost > self.remaining + 1e-9:
                return ExpertAnswer(kind, region, reason="Insufficient expert budget")
            charge = cost if (available or self.charge_unavailable_answers) else 0.0
            answer = ExpertAnswer(kind, region, label=label, name=self.__names.get(label), cost=charge,
                                  available=available, reason=reason)
        elif kind == "relation":
            relation = ("same" if label == other_label else "different") if label and other_label else None
            available = relation is not None
            reason = None if available else "Pair has incomplete annotation"
            if available and cost > self.remaining + 1e-9:
                return ExpertAnswer(kind, region, other, reason="Insufficient expert budget")
            charge = cost if (available or self.charge_unavailable_answers) else 0.0
            answer = ExpertAnswer(kind, region, other, relation=relation, cost=charge,
                                  available=available, reason=reason)
        else:
            attributes = self.__attributes.get(label, {})
            available = bool(attributes)
            charge = cost if (available or self.charge_missing_attribute) else 0.0
            if available and cost > self.remaining + 1e-9:
                return ExpertAnswer(kind, region, reason="Insufficient expert budget")
            answer = ExpertAnswer(kind, region, attributes=attributes, cost=charge,
                                  available=available, reason=None if attributes else "No measured attributes")
        self.attempts += 1
        if answer.available:
            self.valid_answers += 1
        else:
            self.empty_answers += 1
            self.empty_cost_saved += max(0.0, cost - answer.cost)
        self.charged_cost += answer.cost
        self.remaining = max(0., self.remaining - answer.cost)
        self.history.append(answer)
        return answer
