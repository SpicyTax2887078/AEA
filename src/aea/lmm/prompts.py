"""Build local LMM requests exclusively from projected evidence."""

from aea.utils.io import json_text

from aea.agent.hypotheses import ACTIONS
from aea.evidence.evidence_builder import EvidencePackage


def _messages(package: EvidencePackage, instruction: str, payload: dict) -> list[dict]:
    content = [{"type": "image", "image": image} for image in package.images]
    content.append({"type": "text", "text": instruction+"\nINPUT_JSON\n"+json_text(payload)})
    return [{"role":"user", "content":content}]


def build_hypothesis_prompt(evidence, known_class_names, memory, *, known_references=None,
                            factors=(), allowed_actions=ACTIONS):
    request = (
        "Return one JSON array of competing explanations for this region. Each object contains "
        "region_id, hypothesis_type (known|new|shift|mixture|unresolved), candidate_name (or null), "
        "confidence (0–1), rationale, evidence_ids and suggested_tools. Cite only listed evidence IDs. "
        "For ambiguous or rejected regions, give at least two distinct plausible types or use unresolved. "
        "Use anonymous candidates when evidence is weak. For shift, use a known reference class_id, "
        "a supported factor, and test_counterfactual. For a mixture use test_mixture; when two or more "
        "specific endmembers are supported, include their distinct known class_ids, otherwise omit class_ids "
        "to test the full endmember set. State which alternatives the action would distinguish. "
        "False-color channels are mappings. A tool proposal is not a measured result."
    )
    return _messages(evidence, request, {"evidence": evidence.text, "known_classes": known_class_names,
                                        "known_references": known_references or {}, "supported_factors": factors,
                                        "context": memory, "allowed_actions": allowed_actions})


def build_conflict_prompt(evidence, semantic_hypotheses, spectral_scores):
    return _messages(evidence, "Return JSON with conflict explanation and recommended allowed tool.",
                     {"evidence":evidence.text, "semantic_hypotheses":semantic_hypotheses,
                      "spectral_scores":spectral_scores, "allowed_actions":ACTIONS})


def build_expert_question_prompt(evidence, hypotheses, budget):
    return _messages(evidence, "Propose one label, relation or attribute question in JSON, with reason.",
                     {"evidence":evidence.text, "hypotheses":hypotheses, "budget":budget})
