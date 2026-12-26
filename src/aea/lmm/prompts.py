"""Build local LMM requests exclusively from projected evidence."""

from aea.utils.io import json_text

from aea.agent.hypotheses import ACTIONS
from aea.evidence.evidence_builder import EvidencePackage


def _messages(package: EvidencePackage, instruction: str, payload: dict) -> list[dict]:
    content = [{"type": "image", "image": image} for image in package.images]
    content.append({"type": "text", "text": instruction+"\nINPUT_JSON\n"+json_text(payload)})
    return [{"role":"user", "content":content}]


def build_hypothesis_prompt(evidence, known_class_names, memory):
    request = (
        "Reason from the supplied region evidence. List competing hypotheses as JSON objects with "
        "region_id, hypothesis_type (known|new|shift|mixture|unresolved), candidate_name (or null), "
        "rationale, suggested_tools (array), confidence (0–1) and factor (optional: illumination, "
        "baseline, water, red_edge, sensor). Describe how the tool could distinguish the alternatives. "
        "False-color channels are mappings, not true colors. Prefer an anonymous candidate when evidence is weak."
    )
    return _messages(evidence, request, {"evidence": evidence.text, "known_classes": known_class_names,
                                        "context": memory, "allowed_actions": ACTIONS})


def build_conflict_prompt(evidence, semantic_hypotheses, spectral_scores):
    return _messages(evidence, "Return JSON with conflict explanation and recommended allowed tool.",
                     {"evidence":evidence.text, "semantic_hypotheses":semantic_hypotheses,
                      "spectral_scores":spectral_scores, "allowed_actions":ACTIONS})


def build_expert_question_prompt(evidence, hypotheses, budget):
    return _messages(evidence, "Propose one label, relation or attribute question in JSON, with reason.",
                     {"evidence":evidence.text, "hypotheses":hypotheses, "budget":budget})
