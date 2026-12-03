# Ganjina (Ganjina-Urdu)

**An Open Standard Corpus, Normalization Specification, and Preservation Initiative for Urdu AI.**

- **GitHub Repository:** https://github.com/AsadFSD/Ganjina
- **Hugging Face Dataset:** https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu
- **Specification Version:** `v1.0.0`

---

## Mission

**Ganjina** (meaning "Treasure House") addresses two core gaps in Urdu Natural Language Processing:

1. **AI Training Readiness:** Existing Urdu web corpora suffer from mixed Arabic/Persian Unicode codepoints, broken ZWNJ/whitespace, OCR artifacts, high duplication, and unclear licensing. Ganjina delivers a canonicalized, deduplicated, license-tagged, quality-scored Nastaliq (`urd_Arab`) dataset ready for LLM pre-training and fine-tuning.
2. **Language Preservation:** Modern web dumps over-index on news and English-translated text. Ganjina explicitly curates public-domain classical literature, historical prose, poetry, and Urdu idioms (*muhawaray*) & proverbs (*zarb-ul-amsal*) alongside educational and refined web text.

---

## Three-Tier Corpus Architecture

| Tier | Name | Scope & Purpose | Diacritic Policy |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `heritage` | Public-domain classical literature, essays, poetry, and curated idioms & proverbs. | Authentic *aerab* preserved in `text`; stripped keys used for deduplication. |
| **Tier 2** | `knowledge` | Cleaned Urdu Wikipedia, Wikisource, Wikibooks, and open educational/public-domain texts. | Minimal valid *aerab* preserved; stacked noise stripped. |
| **Tier 3** | `web_refined` | Large-scale open web Urdu corpora filtered, canonicalized, deduplicated, PII-redacted, and quality-scored (`0 to 5`). | Minimal valid *aerab* preserved; stacked noise stripped. |

### Permissive-Only Split (`is_permissive = true`)
Every row carries explicit `source`, `license`, and `is_permissive` metadata so commercial and academic labs can isolate verified Public Domain, CC0, CC-BY, or compatible open-licensed documents in a single filter.

---

## Ganjina Urdu Standard (`v1.0`)

Implemented in [Context/Pipelines/ganjina_normalizer.py](Context/Pipelines/ganjina_normalizer.py):

- **Canonical Urdu Codepoints:** Maps Arabic Kaf (`U+0643`) to Urdu Keheh (`U+06A9`), Arabic Yeh and Alef Maksura (`U+064A` / `U+0649`) to Urdu Yeh (`U+06CC`), Arabic Heh (`U+0647`) to Urdu Gol Heh (`U+06C1`), Teh Marbuta (`U+0629`) to Urdu Teh Marbuta Goal (`U+06C3`), and Heh with Yeh Above (`U+06C0`) to Urdu Heh Goal with Hamza (`U+06C2`), while **strictly preserving** Urdu Bari Yeh (`U+06D2`) and Do-Chashmee Heh (`U+06BE`) for aspirated consonants.
- **ZWNJ & Invisible Hygiene:** Strips BOM, soft hyphens, stray bidi marks, and ZWJ while preserving valid inner-word ZWNJ (`U+200C`) boundaries.
- **Script Purity & Language Discrimination:** Filters out non-Urdu Arabic/Persian/regional text, spam, boilerplate web footers, and high-repetition documents.
- **PII Redaction:** Redacts emails, phone numbers, Pakistani CNIC patterns, and IPv4 addresses prior to dataset publication.
- **Quality Scoring (`0 to 5`):** Educational and linguistic rubric for Tier 3 web curation.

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
    ├── Pipelines/     # Normalization, Tier 1-3 curation, HF publisher & unit tests
    └── Samples/       # Runnable audit samples & Tier 1 CC0 idioms seed
```

---

## Licensing

- **Code, Pipeline Scripts, and Standards Specifications:** Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Dataset Rows:** Each document in the published Hugging Face dataset retains its verified upstream license (`PD`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, etc.), recorded per row in the `license` and `is_permissive` columns.
