"""Category prototypes, audited structure updates and protected expert anchors."""

from dataclasses import dataclass, field

import numpy as np

from aea.perception.clustering import hungarian
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


@dataclass
class CategoryEntry:
    concept_id: str
    candidate_name: str | None
    spectral_prototype_mean: list[float]
    spectral_prototype_std: list[float]
    related_concepts: list[str] = field(default_factory=list)
    expert_feedback: list[str] = field(default_factory=list)
    evidence_source: list[str] = field(default_factory=list)
    semantic_status: str = "unresolved"


class CategoryMemory:
    def __init__(self, features: dict, spectra: dict, known_classes, seed: int):
        self.features = features
        self.spectra = spectra
        self.known_classes = known_classes
        self.seed = seed
        self.assignments: dict[int, str] = {}
        self.anchors: dict[int, int] = {}
        self.links: dict[int, set[int]] = {}
        self.cannot: set[frozenset[int]] = set()
        self.names: dict[str, str] = {}
        self.candidates: dict[int, list[str]] = {}
        self.entries: dict[str, CategoryEntry] = {}
        self.index = 0
        self.label_votes: dict[str, dict[int, int]] = {}

    def new_id(self) -> str:
        label = f"u:{self.index}"
        self.index += 1
        return label

    def class_key(self, label: int) -> str:
        return f"k:{label}" if label in self.known_classes else f"e:{label}"

    def component(self, i: int) -> set[int]:
        seen, queue = {i}, [i]
        while queue:
            region = queue.pop()
            next_ids = self.links.get(region, set())-seen
            seen.update(next_ids)
            queue.extend(next_ids)
        return seen

    def _allowed(self, members, target) -> bool:
        members = set(members)
        if target == "?":
            return all(i not in self.anchors for i in members)
        if any(i in self.anchors and self.class_key(self.anchors[i]) != target for i in members):
            return False
        joined = members | {i for i,key in self.assignments.items() if key == target}
        return not any(pair <= joined for pair in self.cannot)

    def move(self, members, target) -> bool:
        members = set().union(*(self.component(i) for i in members))
        if not self._allowed(members, target):
            return False
        for i in members:
            self.assignments[i] = target
        return True

    def expert_update(self, answer) -> None:
        if not answer.available:
            return
        i, j = answer.region, answer.other
        if answer.label is not None:
            before = self.assignments[i]
            if before.startswith("u:") and i not in self.anchors:
                votes = self.label_votes.setdefault(before,{})
                votes[answer.label] = votes.get(answer.label,0)+1
            existing = self.anchors.setdefault(i, answer.label)
            if existing != answer.label:
                raise ValueError("Conflicting expert labels")
            key = self.class_key(answer.label)
            if answer.name:
                self.names[key] = answer.name
            component = self.component(i)
            blocked = {r for pair in self.cannot if pair & component for r in pair-component
                       if self.assignments[r] == key}
            for r in blocked:
                if any(node in self.anchors for node in self.component(r)):
                    raise ValueError("Expert label conflicts with a confirmed relation constraint")
                self.move({r},self.new_id())
            if not self.move(component,key):
                raise ValueError("Expert label conflicts with a relation constraint")
        elif answer.relation == "same":
            a, b = self.assignments[i], self.assignments[j]
            target = a if a.startswith(("k:","e:")) else b if b.startswith(("k:","e:")) else a
            if target == "?":
                target = b if b != "?" else self.new_id()
            if not self.move({i,j}, target):
                # Detach the pair from an incompatible provisional group.
                bounded = {self.class_key(self.anchors[r]) for r in self.component(i)|self.component(j) if r in self.anchors}
                target = next(iter(bounded)) if len(bounded) == 1 else self.new_id()
                if not self.move({i,j}, target):
                    raise ValueError("Inconsistent same-class oracle response")
            self.links.setdefault(i,set()).add(j)
            self.links.setdefault(j,set()).add(i)
        elif answer.relation == "different":
            self.cannot.add(frozenset((i,j)))
            if self.assignments[i] == self.assignments[j] and self.assignments[i] != "?":
                group = self.component(j)
                if any(r in self.anchors for r in group):
                    group = self.component(i)
                if not self.move(group, self.new_id()):
                    raise ValueError("Inconsistent different-class oracle response")

    def align_expert_votes(self) -> list[tuple[str,str]]:
        """Align provisional IDs only from budgeted labels, keeping anchored class keys fixed."""
        groups = sorted(self.label_votes)
        labels = sorted({label for votes in self.label_votes.values() for label in votes})
        if not groups or not labels:
            return []
        table = np.array([[self.label_votes[group].get(label,0) for label in labels] for group in groups])
        updates = []
        for row,col in hungarian(table):
            if table[row,col] < 2 or table[row,col] != table[row].sum():
                continue
            source,target = groups[row],self.class_key(labels[col])
            members = {i for i,key in self.assignments.items() if key == source}
            if members and self.move(members,target):
                updates.append((source,target))
        return updates

    def merge(self, i, j) -> bool:
        a, b = self.assignments[i], self.assignments[j]
        if "?" in (a,b) or a == b:
            return False
        if b.startswith(("k:","e:")) and not a.startswith(("k:","e:")):
            a,b = b,a
        return self.move({r for r,key in self.assignments.items() if key == b}, a)

    def split(self, i) -> bool:
        key = self.assignments[i]
        members = sorted(r for r,k in self.assignments.items() if k == key)
        if key == "?" or len(members) < 4:
            return False
        values = np.stack([self.features[r] for r in members])
        with threadpool_limits(limits=1):
            labels = KMeans(n_clusters=2, random_state=self.seed, n_init=4).fit_predict(values)
        # Pick the partition opposite the initiating region and leave confirmed anchors attached.
        side = labels[members.index(i)]
        moved = {r for r,k in zip(members,labels) if k != side and
                 not any(a in self.anchors for a in self.component(r))}
        if not moved or any(not self.component(r) <= moved for r in moved):
            return False
        return self.move(moved, self.new_id())

    def refresh(self, sources: dict, minimum: int = 1) -> dict[str, tuple[np.ndarray, list[int]]]:
        groups = {}
        for i,key in self.assignments.items():
            if key != "?":
                groups.setdefault(key,[]).append(i)
        self.entries = {}
        prototypes = {}
        for key, members in groups.items():
            if key.startswith("u:") and len(members) < minimum:
                continue
            stable = [i for i in members if i in self.anchors]
            fit = stable if stable and key.startswith("k:") else members
            features = np.stack([self.features[i] for i in fit])
            spectra = np.stack([self.spectra[i] for i in fit])
            provenance = sorted({source for i in members for source in sources.get(i,[])})
            related = {self.assignments[j] for i in members for pair in self.cannot if i in pair
                       for j in pair if j != i and self.assignments[j] != key}
            suggestions = [name for i in members for name in self.candidates.get(i,())]
            name = self.names.get(key) or (suggestions[0] if suggestions else None)
            self.entries[key] = CategoryEntry(key,name,spectra.mean(0).tolist(),spectra.std(0).tolist(),
                                              sorted(related),[f"confirmed region {i}" for i in stable],provenance,
                                              "confirmed" if stable else "candidate")
            prototypes[key] = (features.mean(0), members)
        return prototypes

    def retrieve(self, query_embedding, exclude: int, limit=3) -> list[dict]:
        # Leave the current region out. Return relation/anchor facts without recycling unverified names.
        available = [i for i in self.anchors if i != exclude]
        available.sort(key=lambda i: float(np.linalg.norm(self.features[i]-query_embedding)))
        return [{"region":i, "concept":self.class_key(self.anchors[i]), "status":"expert_or_initial_anchor",
                 "name":self.names.get(self.class_key(self.anchors[i]))} for i in available[:limit]]
