"""Explicit evidence views for modality ablations."""

from dataclasses import dataclass

from .tools import EvidenceTools, ToolResult

MODES = {"rgb_only", "rgb_fc", "rgb_fc_spectrum", "rgb_fc_spectrum_attrs", "full"}


@dataclass
class EvidencePackage:
    text: dict
    images: list


def pack_observation(result: ToolResult) -> dict:
    data = result.structured
    if result.tool == "search_spectral_library":
        # Names and free-form source paths from reference files are excluded from prompts.
        data = {"matches": [{key: m[key] for key in ("sam", "euclidean", "correlation", "coverage")}
                            for m in data.get("matches", [])]}
    elif result.tool == "test_counterfactual":
        data = {key: val for key, val in data.items() if key != "transformed"}
    elif result.tool == "retrieve_knowledge":
        matches = data.get("matches", [])
        data = {"matching_documents":len(matches),
                "vetted_observations":[str(entry["text"])[:450] for entry in matches if entry.get("prompt_safe") is True]}
    return {"tool": result.tool, "available": result.available, "structured": data}


class EvidenceBuilder:
    def __init__(self, tools: EvidenceTools, mode: str):
        if mode not in MODES:
            raise ValueError(f"Unknown LMM evidence view: {mode}")
        self.tools, self.mode = tools, mode

    def build(self, region_id: int, scores: dict, history: list[ToolResult]) -> EvidencePackage:
        inspected = self.tools.inspect_region(region_id)
        info = inspected.structured
        number_images = 1 if self.mode == "rgb_only" else 2
        evidence = {"region_id": region_id, "composites": info["composites"][:number_images]}
        if self.mode in {"rgb_fc_spectrum", "rgb_fc_spectrum_attrs", "full"}:
            result = self.tools.extract_spectrum(region_id).structured
            stride = max(1, (len(result["mean"])+47)//48)
            evidence["spectrum"] = {"mean": result["mean"][::stride], "std": result["std"][::stride],
                                    "wavelength_nm": result["wavelength_nm"][::stride] if result["wavelength_nm"] else None}
        if self.mode in {"rgb_fc_spectrum_attrs", "full"}:
            attrs = self.tools.analyze_bands(region_id).structured
            evidence["spectral_attributes"] = {key: attrs[key] for key in
                                               ("red_edge_nm", "red_edge_slope", "ndvi", "ndwi", "ndwi_variant")}
        if self.mode == "full":
            evidence.update(scores=scores, area=info["area"], neighbors=info["neighbors"],
                            retrieved_evidence=[pack_observation(item) for item in history[-4:]])
        refs = {key: key for key in ("composites", "spectrum", "spectral_attributes", "scores")
                if key in evidence}
        for offset, item in enumerate(evidence.get("retrieved_evidence", [])):
            token = f"observation:{max(0, len(history)-4)+offset}"
            item["evidence_id"] = token
            refs[token] = item["tool"]
        evidence["evidence_ids"] = refs
        return EvidencePackage(evidence, inspected.images[:number_images])
