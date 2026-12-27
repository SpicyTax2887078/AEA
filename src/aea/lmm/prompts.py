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
        "Reason from the supplied region evidence. Return a JSON array of competing hypotheses. "
        "Each object must contain: region_id, hypothesis_type (known|new|shift|mixture|unresolved), "
        "candidate_name (or null), rationale, evidence_ids (array of evidence/tool identifiers you used), "
        "suggested_tools (array of allowed actions), confidence (0–1), and factor (optional: illumination, "
        "baseline, water, red_edge, sensor).\n"
        "If the evidence is ambiguous or weak, return at least two plausible competing hypotheses "
        "(for example new vs shift vs mixture) and include one unresolved hypothesis rather than forcing "
        "a single confident known label. For shift, specify the known class_name and factor; for mixture, "
        "suggest test_mixture; for shift, suggest test_counterfactual. Describe how each suggested tool "
        "distinguishes the alternatives. False-color channels are mappings, not true colors."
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
