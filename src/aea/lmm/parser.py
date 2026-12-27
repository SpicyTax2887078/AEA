"""Parse model JSON and validate evidence and action parameters."""

import json
import logging
import math
import re

from aea.agent.hypotheses import ACTIONS, KINDS, Hypothesis, HypothesisSet
from aea.evidence.counterfactual import RANGES

LOGGER = logging.getLogger(__name__)
FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])')


def _decode(text):
    fence = FENCE.search(text)
    candidate = fence.group(1).strip() if fence else text.strip()
    if not candidate.startswith(("{", "[")):
        start = re.search(r"[\[{]", candidate)
        candidate = candidate[start.start():] if start else candidate
    decoder = json.JSONDecoder()
    try:
        return decoder.raw_decode(candidate)[0], False
    except ValueError:
        fixed = TRAILING_COMMA.sub(lambda match: match.group(1) or "", candidate)
        return decoder.raw_decode(fixed)[0], True


def parse_hypotheses(text: str, region: int, *, known_ids=None, factors=RANGES, evidence_ids=None) -> HypothesisSet:
    issues = set()
    try:
        root, repaired = _decode(text)
        if repaired:
            issues.add("trailing_comma_repaired")
    except (ValueError, TypeError, AttributeError, RecursionError):
        root = None
        issues.add("invalid_json")
    rows = root.get("hypotheses", [root]) if isinstance(root, dict) else root
    found = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        kind = row.get("hypothesis_type")
        if kind not in KINDS or str(row.get("region_id", region)) != str(region):
            continue
        try:
            confidence = float(row.get("confidence", .5))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(confidence):
            continue
        actions = row.get("suggested_tools", [])
        actions = [tool for tool in actions if tool in ACTIONS] if isinstance(actions, list) else []
        refs = row.get("evidence_ids", row.get("evidence", []))
        refs = tuple(item[:80] for item in refs[:12] if isinstance(item, str) and
                     (evidence_ids is None or item in evidence_ids)) if isinstance(refs, list) else ()
        label = row.get("class_id")
        factor = row.get("factor")
        members = row.get("class_ids")
        valid_label = type(label) is int and label > 0 and (known_ids is None or label in known_ids)
        valid_factor = isinstance(factor, str) and factor in factors
        valid_members = (isinstance(members, list) and 2 <= len(members) <= 8 and
                         all(type(item) is int and item > 0 and
                             (known_ids is None or item in known_ids) for item in members) and
                         len(set(members)) == len(members))
        if known_ids is not None and (kind != "shift" or not (valid_label and valid_factor)):
            if "test_counterfactual" in actions:
                issues.add("unsupported_counterfactual_parameters")
            actions = [action for action in actions if action != "test_counterfactual"]
        if known_ids is not None and (kind != "mixture" or (members is not None and not valid_members)):
            if "test_mixture" in actions:
                issues.add("unsupported_mixture_endmembers")
            actions = [action for action in actions if action != "test_mixture"]
        name = row.get("candidate_name")
        hypothesis = Hypothesis(
            region, kind, name[:120] if isinstance(name, str) else None,
            min(1., max(0., confidence)), evidence=refs,
            rationale=str(row.get("rationale", ""))[:500], suggested_tools=tuple(dict.fromkeys(actions)),
            factor=factor if valid_factor else None, class_id=label if valid_label else None,
            class_ids=tuple(sorted(members)) if valid_members else (),
        )
        if kind not in found or hypothesis.confidence > found[kind].confidence:
            found[kind] = hypothesis
    if found:
        return HypothesisSet(region, list(found.values()), tuple(sorted(issues)))
    LOGGER.warning("Invalid hypothesis output for region %s", region)
    issues.add("no_valid_hypotheses")
    return HypothesisSet(region, [Hypothesis(region, "unresolved", confidence=1., source="parse_fallback")],
                         tuple(sorted(issues)))
