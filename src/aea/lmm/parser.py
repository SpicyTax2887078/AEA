"""Parse and validate model JSON without executing model output."""

import json
import logging
import math
import re

from aea.agent.hypotheses import ACTIONS, KINDS, Hypothesis, HypothesisSet

LOGGER = logging.getLogger(__name__)


def parse_hypotheses(text: str, region: int) -> HypothesisSet:
    decoder = json.JSONDecoder()
    found = {}
    for match in re.finditer(r"[\[{]", text):
        try:
            root, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        rows = root.get("hypotheses", [root]) if isinstance(root, dict) else root
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            kind = row.get("hypothesis_type")
            if kind not in KINDS or str(row.get("region_id", region)) != str(region):
                continue
            try:
                confidence = float(row.get("confidence", .5))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(confidence):
                continue
            actions = row.get("suggested_tools", [])
            if not isinstance(actions, list):
                actions = []
            name = row.get("candidate_name")
            evidence_ids = row.get("evidence_ids", row.get("evidence", []))
            if not isinstance(evidence_ids, list):
                evidence_ids = []
            evidence_ids = tuple(str(item)[:80] for item in evidence_ids[:12])
            hypothesis = Hypothesis(region, kind, name[:120] if isinstance(name, str) else None,
                                    min(1.,max(0.,confidence)),
                                    evidence=evidence_ids,
                                    rationale=str(row.get("rationale",""))[:500],
                                    suggested_tools=tuple(tool for tool in actions if tool in ACTIONS),
                                    factor=row.get("factor") if row.get("factor") in
                                    ("illumination","baseline","water","red_edge","sensor") else None)
            if kind not in found or hypothesis.confidence > found[kind].confidence:
                found[kind] = hypothesis
        if found:
            return HypothesisSet(region, list(found.values()))
    LOGGER.warning("Invalid hypothesis output for region %s", region)
    return HypothesisSet(region, [Hypothesis(region, "unresolved", confidence=1., source="parse_fallback")])
