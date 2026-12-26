# Data provenance

Last updated: 2026-12-24

## HongHu class names

- File: `data/honghu_class_names.json`
- Dataset: WHU-Hi-HongHu (Wuhan University RSIDEA UAV-borne hyperspectral benchmark; 940 x 475 pixels, 270 bands, 400-1000 nm).
- Source: WHU-Hi-HongHu official 22-class naming from the WHU-Hi dataset card/README (retrieved 2026-12-23 from huggingface.co/datasets/danaroth/whu_hi; dataset originally released by RSIDEA, Wuhan University).
- Citation: Zhong, Y., Hu, X., Luo, C., Wang, X., Zhao, J., Zhang, L. (2020). WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H2) benchmark datasets and classifier for precise crop identification based on deep convolutional neural network with CRF. Remote Sensing of Environment, 250, 112012. https://doi.org/10.1016/j.rse.2020.112012
- Verification: pixel counts for classes 1-22 in `WHU-Hi-HongHu_gt.bsq` match the official table exactly (22/22).
- Split discipline: only the 12 known class names are passed to the policy; hidden class 13-22 names never enter LMM prompts or the knowledge base.

## Spectral library

Manifest: `data/spectral_library/manifest.json` (SHA-256: 44960b6730e0f19734bc08579591db2081624cac6688dd70293d394f099a7844; 2974 rows: 2457 USGS + 6 CROPSPECPK + 511 ECOSTRESS).

### USGS Spectral Library Version 7 (splib07a)

- Official archive: `ASCIIdata_splib07a.zip` (21,812,828 bytes, SHA-256 d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c), downloaded 2026-12-24 from ScienceBase item 586e8c88e4b0f5ce109fccae (parent item 5807a2a2e4b0841e59e3a18d) through the local proxy.
- Local/server copy: `data/spectral_library/usgs/` (2,457 chapter spectra + 4 wavelength files + 6 FWHM files + 681 errorbar files; chapters A, C, L, M, O, S, V).
- Citation: Kokaly, R.F., et al. (2017). USGS Spectral Library Version 7. U.S. Geological Survey Data Series 1035. https://doi.org/10.3133/ds1035
- Spectrum-to-wavelength pairing uses channel count: 2151 -> ASD, 224 -> AVIRIS 1996, 480 -> BECK, 4595 -> NIC4. All 2,457 spectra are in the manifest; 1,803 overlap the HongHu 270-band grid (401.81-999.28 nm) and load with 0 errors.
- Resampling caveat: HongHu matching uses linear interpolation over overlapping wavelengths with >=70% HongHu-band coverage; no HongHu sensor response function/FWHM convolution is applied. Reference spectra are supporting evidence, not class labels.

### CROPSPECPK v2

- Local copy: `data/spectral_library/cropspecpk/` (Maize_1-3.csv, Wheat_1-3.csv extracted from the CROPSPECPK PDF tables).
- Zenodo record: 18689372, DOI https://doi.org/10.5281/zenodo.18689372, title "CROPSPECPK: Spectral Library for Seasonal Crops", publication date 2026-02-18, license CC BY 4.0.
- Source package verification: local `data_public/cropspecpk/data.zip` (1,121,859 bytes) MD5 9a4f4ef0da6fe696bb161922c4370693 and `Pseudocode.zip` (119,307 bytes) MD5 c482288b6bd5ac6556d4c19f952e4cac match the Zenodo record exactly.
- Companion paper: Raza, D., et al. (2026). Development of a spectral library (CROPSPECPK) for major crops through spectroscopy modeling and in-situ spectrometer data. BMC Plant Biology. https://doi.org/10.1186/s12870-026-08387-z
- Scope note: CROPSPECPK is not HongHu in-situ data and its crop names are not HongHu ground truth.

### ECOSTRESS Spectral Library Version 1.0

- Included locally at `data/spectral_library/ecostress/` (source: https://speclib.jpl.nasa.gov/):
  - `vegetation/` (310 files)
  - `non_photosynthetic_vegetation/` (123 files)
  - `soil/` (69 files)
  - `water/` (9 files)
- Total 511 files; manifest rows 1302; manifest SHA-256 updated: 2e42ec5c8ffbc5658172fef9b09faa86fcec7b4185f4422bba0afb1c0418e48d.
- Citation: Meerdink, S.K., Hook, S.J., Roberts, D.A., Abbott, E.A. (2019). The ECOSTRESS spectral library version 1.0. Remote Sensing of Environment, 230, 111196. https://doi.org/10.1016/j.rse.2019.05.015
- Note: ECOSTRESS files contain material/vegetation reference spectra measured in different facilities; they are supporting evidence, not HongHu class truth. The TIR-only files are retained in the library but are filtered out by the HongHu wavelength-overlap check. ECOSTRESS was retrieved locally through the local proxy and then copied to the server.
- Resampling caveat: same linear-interpolation limitation applies; no HongHu sensor response function is applied.

## Knowledge base

- Structured file: `data/knowledge_base.json` (SHA-256: 8a6a60e8a5078b8b2e21cb5183d5674799240f86576d66cd9f23487d7813afd9; 3,440 entries).
  - 24 curated generic domain/reasoning principles.
  - 3,416 full CGIAR Crop Ontology terms extracted from CO_321 (Wheat, 1,280), CO_322 (Maize, 906), CO_348 (Brassica, 401), CO_358 (Cotton, 829); 1,827 terms carry definitions.
  - Each ontology entry includes term_id, ontology_id/title, label, definition, synonyms, categories, entities, attributes, relations, source_url, license (CC BY 4.0), sources, prompt_safe, and retrieval text.
- Rebuild script: `scripts/build_knowledge_base.py` (reads `data/knowledge_base/raw/crop_ontology/*.owl`; rerun after updating raw sources).
- Citation metadata: `data/knowledge_sources.json` (16 sources); manifest: `data/knowledge_base_manifest.json` (entry counts, ontology counts, raw source SHA-256).
- Raw downloaded sources (not passed to prompts):
  - `data/knowledge_base/raw/crop_ontology/` (metadata.yaml + CO_348/CO_358/CO_321/CO_322 RDF, retrieved from https://cropontology.org/, CC BY 4.0)
  - `data/knowledge_base/raw/fao_crop_calendar/` (crops.json, countries.json from https://api-cropcalendar.apps.fao.org/api/v1/)
  - `data/knowledge_base/raw/usda_plants/` (plantlst.txt 93,157 rows, Non_LichenFungi.txt 379 rows, SOURCE.json; retrieved 2026-12-25 from https://plants.sc.egov.usda.gov/DocumentLibrary/Txt/plantlst.txt)
- USDA PLANTS structured export: `data/knowledge_base/usda_plants_terms.jsonl` (93,157 rows; prompt_safe 92,975; 182 rows flagged non-prompt-safe due to hidden-name exact matches); citation: USDA, NRCS. The PLANTS Database (https://plants.usda.gov/). Data not copyrighted; free for any use with citation.
- FAO Crop Calendar API returned 58 countries and does not include China; it is kept only as a semantic prior, never as local HongHu ground truth.
- Hidden HongHu class 13-22 names were checked against all prompt-safe text; 0 hits. Knowledge base retrieval is lexical; no external dataset truth is included.
