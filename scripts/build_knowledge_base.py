"""Build the full structured knowledge base from local verified sources.

Sources:
- data/knowledge_base/raw/crop_ontology/*.owl (CGIAR Crop Ontology RDF, CC BY 4.0)
- curated generic entries already in data/knowledge_base.json
The full ontology terms are expanded into structured entries with labels,
definitions, synonyms, categories, relations, source URL, and prompt_safe flags.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path("/data1/sunm35/AEA")
DATA = ROOT / "data"
RAW = DATA / "knowledge_base" / "raw" / "crop_ontology"
KB_PATH = DATA / "knowledge_base.json"
SOURCES_PATH = DATA / "knowledge_sources.json"
MANIFEST_PATH = DATA / "knowledge_base_manifest.json"

NS = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "crop": "https://cropontology.org/rdf/",
}
ONTOLOGIES = {
    "CO_321": {"title": "Wheat ontology", "url": "https://cropontology.org/ontology/CO_321"},
    "CO_322": {"title": "Maize ontology", "url": "https://cropontology.org/ontology/CO_322"},
    "CO_348": {"title": "Brassica ontology", "url": "https://cropontology.org/ontology/CO_348"},
    "CO_358": {"title": "Cotton ontology", "url": "https://cropontology.org/ontology/CO_358"},
}


def _texts(node, tag):
    return [e.text.strip() for e in node.findall(tag, NS) if e.text and e.text.strip()]


def _local(url):
    return url.rsplit("/", 1)[-1].rsplit("#", 1)[-1] if url else url


def parse_ontology(path: Path):
    root = ET.parse(path).getroot()
    entries = []
    for cls in root.findall("owl:Class", NS):
        about = cls.attrib.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about")
        if not about:
            continue
        term_id = _local(about)
        ontology_id = term_id.split(":", 1)[0]
        if ontology_id not in ONTOLOGIES:
            continue
        labels = _texts(cls, "rdfs:label")
        definitions = _texts(cls, "skos:definition")
        synonyms = _texts(cls, "skos:altLabel")
        acronyms = _texts(cls, "{https://cropontology.org/rdf/}acronym")
        entities = _texts(cls, "{https://cropontology.org/rdf/}entity")
        attributes = _texts(cls, "{https://cropontology.org/rdf/}attribute")
        categories = []
        relations = {}
        for sc in cls.findall("rdfs:subClassOf", NS):
            resource = sc.attrib.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource")
            if resource:
                categories.append(_local(resource))
                continue
            restriction = sc.find("owl:Restriction", NS)
            if restriction is None:
                continue
            prop_el = restriction.find("owl:onProperty", NS)
            val_el = restriction.find("owl:someValuesFrom", NS)
            if prop_el is None or val_el is None:
                continue
            prop = _local(prop_el.attrib.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource", ""))
            val = _local(val_el.attrib.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource", ""))
            if prop and val:
                relations.setdefault(prop, []).append(val)
        for k in ("entity", "attribute", "acronym"):
            if k == "entity":
                pass
        if not labels:
            continue
        label = labels[0]
        definition = definitions[0] if definitions else ""
        parts = [label]
        if definition:
            parts.append("Definition: " + definition)
        extra_syn = [s for s in synonyms if s != label]
        if extra_syn:
            parts.append("Synonyms: " + ", ".join(extra_syn))
        if categories:
            parts.append("Categories: " + ", ".join(sorted(set(categories))))
        if entities:
            parts.append("Entities: " + ", ".join(sorted(set(entities))))
        if attributes:
            parts.append("Attributes: " + ", ".join(sorted(set(attributes))))
        if relations:
            rel_text = "; ".join(f"{k}: {', '.join(sorted(set(v)))}" for k, v in sorted(relations.items()))
            parts.append("Relations: " + rel_text)
        text = ". ".join(parts)
        entries.append({
            "id": f"crop_ontology:{term_id}",
            "text": text,
            "prompt_safe": None,
            "sources": ["cgiar_crop_ontology"],
            "term_id": term_id,
            "ontology_id": ontology_id,
            "ontology_title": ONTOLOGIES[ontology_id]["title"],
            "ontology_url": ONTOLOGIES[ontology_id]["url"],
            "label": label,
            "definition": definition,
            "synonyms": extra_syn,
            "acronyms": acronyms,
            "categories": sorted(set(categories)),
            "entities": entities,
            "attributes": attributes,
            "relations": relations,
            "source_url": about,
            "license": "CC BY 4.0",
        })
    return entries


def main():
    class_names = json.loads((DATA / "honghu_class_names.json").read_text())
    hidden = [class_names[str(i)] for i in range(13, 23)]
    curated = json.loads(KB_PATH.read_text())
    curated = [e for e in curated if not str(e.get("id", "")).startswith("crop_ontology:")]
    ontology_entries = []
    for p in sorted(RAW.glob("*.owl")):
        ontology_entries.extend(parse_ontology(p))
    for entry in ontology_entries:
        entry["prompt_safe"] = not any(
            re.search(r"(?<!\w)" + re.escape(h) + r"(?!\w)", entry["text"], re.IGNORECASE)
            for h in hidden
        )
    # dedupe by term id
    seen = set()
    unique = []
    for entry in ontology_entries:
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        unique.append(entry)
    ontology_entries = sorted(unique, key=lambda e: e["id"])
    all_entries = curated + ontology_entries
    KB_PATH.write_text(json.dumps(all_entries, ensure_ascii=False, indent=1), encoding="utf-8")

    sources = json.loads(SOURCES_PATH.read_text())
    if "cgiar_crop_ontology" in sources:
        sources["cgiar_crop_ontology"]["ontologies"] = {
            k: {"title": v["title"], "url": v["url"], "rdf_url": f"https://cropontology.org/ontology/{k}/rdf"}
            for k, v in ONTOLOGIES.items()
        }
        sources["cgiar_crop_ontology"]["license"] = "CC BY 4.0"
    SOURCES_PATH.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "version": "1.1",
        "updated": "2026-12-24",
        "knowledge_file": "knowledge_base.json",
        "sources_file": "knowledge_sources.json",
        "entry_count": len(all_entries),
        "curated_entries": len(curated),
        "ontology_entries": len(ontology_entries),
        "ontology_entries_with_definition": sum(bool(e["definition"]) for e in ontology_entries),
        "ontology_entries_prompt_safe": sum(bool(e["prompt_safe"]) for e in ontology_entries),
        "ontology_counts": {k: sum(e["ontology_id"] == k for e in ontology_entries) for k in ONTOLOGIES},
        "sources": {
            "cgiar_crop_ontology": {"name": "CGIAR Crop Ontology", "url": "https://cropontology.org/", "license": "CC BY 4.0"},
            "fao_crop_calendar": {"name": "FAO Crop Calendar", "url": "https://cropcalendar.apps.fao.org/", "note": "Country list returned by API does not include China; semantic prior only."},
            "usda_plants": {"name": "USDA PLANTS", "url": "https://plants.usda.gov/", "status": "unavailable from this network (DNS/TLS failed); not integrated"},
        },
    }
    # preserve raw file hashes
    import hashlib
    raw_files = []
    for p in sorted((DATA / "knowledge_base" / "raw").rglob("*")):
        if p.is_file():
            raw_files.append({"path": str(p.relative_to(DATA)), "bytes": p.stat().st_size,
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    manifest["raw_sources"] = raw_files
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("entry_count", "curated_entries", "ontology_entries", "ontology_entries_with_definition", "ontology_entries_prompt_safe", "ontology_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
