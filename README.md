# Ganjina (`Ganjina-Urdu` / گنجینہ)

**An Open Standard Corpus, Normalization Specification, and Preservation Initiative for Urdu AI.**

- **GitHub Repository:** https://github.com/AsadFSD/Ganjina
- **Hugging Face Dataset:** https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu
- **Specification Version:** `v1.0.0`

---

## Mission

**Ganjina** (*گنجینہ* — "Treasure House") addresses two core gaps in Urdu Natural Language Processing:

1. **AI Training Readiness:** Existing Urdu web corpora suffer from mixed Arabic/Persian Unicode codepoints, broken ZWNJ/whitespace, OCR artifacts, high duplication, and unclear licensing. Ganjina delivers a canonicalized, deduplicated, license-tagged, quality-scored Nastaliq (`urd_Arab`) dataset ready for LLM pre-training and fine-tuning.
2. **Language Preservation:** Modern web dumps over-index on news and English-translated text. Ganjina explicitly curates public-domain classical literature, historical prose, poetry, and Urdu idioms (*muhawaray*) & proverbs (*zarb-ul-amsal*) alongside educational and refined web text.

---

## Three-Tier Corpus Architecture

| Tier | Name | Scope & Purpose | Diacritic Policy |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `heritage` | Public-domain classical literature, essays, poetry, and curated idioms & proverbs. | Authentic *aerab* preserved in `text`; stripped keys used for deduplication. |
| **Tier 2** | `knowledge` | Cleaned Urdu Wikipedia, Wikisource, Wikibooks, and open educational/public-domain texts. | Minimal valid *aerab* preserved; stacked noise stripped. |
| **Tier 3** | `web_refined` | Large-scale open web Urdu corpora filtered, canonicalized, deduplicated, PII-redacted, and quality-scored (`0–5`). | Minimal valid *aerab* preserved; stacked noise stripped. |

### Permissive-Only Split (`is_permissive = true`)
Every row carries explicit `source`, `license`, and `is_permissive` metadata so commercial and academic labs can isolate verified Public Domain, CC0, CC-BY, or compatible open-licensed documents in a single filter.

---

## Ganjina Urdu Standard (`v1.0`)

Defined in [Context/Standards/urdu-text-standard-v1.md](Context/Standards/urdu-text-standard-v1.md) and implemented in [Context/Pipelines/ganjina_normalizer.py](Context/Pipelines/ganjina_normalizer.py):

- **Canonical Urdu Codepoints:** Maps Arabic `ك` (`U+0643`) → `ک` (`U+06A9`), `ي`/`ى` (`U+064A`/`U+0649`) → `ی` (`U+06CC`), `ه` (`U+0647`) → `ہ` (`U+06C1`), `ة` (`U+0629`) → `ۃ` (`U+06C3`), `ۀ` (`U+06C0`) → `ۂ` (`U+06C2`), while **strictly preserving** Urdu Bari Yeh `ے` (`U+06D2`) and Do-Chashmee Heh `ھ` (`U+06BE`) for aspirated consonants (`بھ`, `پھ`, `تھ`, `ٹھ`, `جھ`, `چھ`, `دھ`, `ڈھ`, `کھ`, `گھ`).
- **ZWNJ & Invisible Hygiene:** Strips BOM, soft hyphens, stray bidi marks, and ZWJ while preserving valid inner-word ZWNJ (`U+200C`) boundaries.
- **Script Purity & Language Discrimination:** Filters out non-Urdu Arabic/Persian/regional text, spam, boilerplate web footers, and high-repetition documents.
- **PII Redaction:** Redacts emails, phone numbers, Pakistani CNIC patterns, and IPv4 addresses prior to dataset publication.
- **Quality Scoring (`0–5`):** FineWeb-Edu–inspired educational & linguistic rubric for Tier 3 web curation.

---

## Quick Start (Normalizer & Audit CLI)

`ganjina_normalizer.py` uses **zero external dependencies** (Python 3 standard library only):

```bash
# Run unit tests
python3 -m unittest discover -s Context/Pipelines -v

# Run audit on sample documents
python3 Context/Pipelines/ganjina_normalizer.py --audit-file Context/Samples/normalizer_audit_samples.json
```

```python
from Context.Pipelines.ganjina_normalizer import analyze_document, build_ganjina_record

result = analyze_document(raw_text, tier="web_refined")
if result.passed:
    record = build_ganjina_record(
        result=result,
        tier="web_refined",
        register="web_prose",
        domain="general",
        era="modern",
        source="example_source",
        license_name="ODC-By-1.0",
        is_permissive=True,
    )
```

---

## Repository Layout

```text
.
├── LICENSE
├── README.md
└── Context/
    ├── Planning/      # Project charter & audited source/license registry
    ├── Standards/     # Ganjina Urdu Standard v1.0 & Parquet schema
    ├── Pipelines/     # Lean curation, normalization & test scripts
    ├── Samples/       # Auditable before/after test cases
    ├── Release/       # Hugging Face Dataset Card & technical report drafts
    └── Records/       # Chronological human-readable engineering logs
```

---

## Licensing

- **Code, Pipeline Scripts, and Standards Specifications:** Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Dataset Rows:** Each document in the published Hugging Face dataset retains its verified upstream license (`PD`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, etc.), recorded per row in the `license` and `is_permissive` columns.
