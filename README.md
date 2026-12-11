# Ganjina (Ganjina-Urdu)

**An Open Corpus, Normalization Standard, and Language Preservation Project for Urdu AI.**

- **GitHub Repository:** https://github.com/AsadFSD/Ganjina
- **Hugging Face Dataset:** https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu
- **Live Corpus Size:** 1,647,879 documents / 887,498,530 words across 69 Parquet shards
- **Pipeline Version:** `2.0.0`

---

## Mission

**Ganjina** (meaning "Treasure House") addresses two core gaps in Urdu Natural Language Processing:

1. **AI Training Readiness:** Raw Urdu web dumps mix Arabic and Persian Unicode codepoints, drop or corrupt ZWNJ spacing, leak PII, and include repetitive crawl spam. Ganjina normalizes, deduplicates, license-tags, and quality-scores Nastaliq (`urd_Arab`) text so it is ready for tokenizer training, pre-training, and fine-tuning.
2. **Language Preservation:** Web crawls heavily favor translated news blurbs. Ganjina separates verified public-domain heritage prose, classical poetry, idioms, and proverbs from educational reference text and refined web crawl data.

---

## Three-Tier Architecture (`Asadbuilds/GanjinaUrdu`)

| Tier | Config Name | Live Docs (`v1.1.0`) | Scope and Purpose | Diacritic Policy |
| :--- | :--- | ---: | :--- | :--- |
| **Tier 1** | `heritage` | 218 | Public-domain Urdu idioms, proverbs, classical prose, and poetry. | Original *aerab* preserved in `text`; stripped keys used for deduplication. |
| **Tier 2** | `knowledge` | 88,497 | Cleaned Urdu Wikipedia and Wikibooks educational articles. | Minimal valid *aerab* preserved; stacked noise stripped. |
| **Tier 3** | `web_refined` | 1,559,164 | Filtered, deduplicated, PII-redacted Urdu web documents scored from `0 to 5`. | Minimal valid *aerab* preserved; stacked noise stripped. |

Every row includes explicit `source`, `license`, and `is_permissive` metadata (`1,559,214` permissive documents / `94.6%` of the live corpus).

---

## Normalization Standard (`v2.0.0`)

Implemented in [normalizer.py](Context/Pipelines/normalizer.py) using the Python standard library only:

- **Canonical Urdu Codepoints:** Maps Arabic Kaf (`U+0643`) to Urdu Keheh (`U+06A9`), Arabic Yeh and Alef Maksura (`U+064A` / `U+0649`) to Urdu Yeh (`U+06CC`), Arabic Heh (`U+0647`) to Urdu Gol Heh (`U+06C1`), Teh Marbuta (`U+0629`) to Urdu Teh Marbuta Goal (`U+06C3`), and Heh with Yeh Above (`U+06C0`) to Urdu Heh Goal with Hamza (`U+06C2`), while keeping Urdu Bari Yeh (`U+06D2`) and aspirated Do-Chashmee Heh (`U+06BE`) intact.
- **ZWNJ and Invisible Hygiene:** Strips BOM, soft hyphens, stray directional marks, and ZWJ while keeping valid inner-word ZWNJ (`U+200C`) morpheme joins.
- **Script Purity, Language ID, and OCR Gate:** Filters out Arabic, Persian, regional-script leakage, repeated-line spam, trailing boilerplate, and OCR single-letter garble (`ocr_garble_detected`).
- **Classical Book Chunking:** Splits long public-domain prose along paragraph and sentence boundaries (`chunk_classical_text`).
- **PII Redaction:** Replaces emails, Pakistani and international phone numbers, CNIC numbers, and IPv4 addresses with typed placeholders (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`).

---

## Pipeline Modules (`v2.0.0`)

- [normalizer.py](Context/Pipelines/normalizer.py): Text normalization, purity filtering, OCR garble detection, PII redaction, and classical text chunking.
- [curation.py](Context/Pipelines/curation.py): Tier 1 and Tier 2 curation from local JSON, plain-text book directories (`textdir`), Urdu Poetry, Wikipedia, and Wikibooks.
- [webstream.py](Context/Pipelines/webstream.py): Streaming Tier 3 curation (`FineWeb-2`, `MADLAD-400`, `HPLT 2.0`, `CulturaX`), cross-source Hub deduplication, L4 GPU quality scoring, and `gold` (`quality_score >= 4`) split export.
- [benchmark.py](Context/Pipelines/benchmark.py): Measures normalization cleanup rates and compares LLM tokenizer fertility before and after normalization.
- [tokenizer.py](Context/Pipelines/tokenizer.py): Trains a native `32,768`-vocab Byte-Level BPE Nastaliq Urdu tokenizer directly on Ganjina and benchmarks it against multilingual tokenizers.
- [evaluate.py](Context/Pipelines/evaluate.py): Runs held-out causal LM perplexity and bits-per-byte evaluation, including controlled A/B continued pre-training checks comparing raw web Urdu against Ganjina curated Urdu.
- [publisher.py](Context/Pipelines/publisher.py): Aggregates live shard statistics across Hugging Face Hub and publishes the Dataset Card with benchmark, tokenizer, and LM evaluation tables.

---

## Quick Start

Run the local test suite and sample audits:

```bash
python3 -B -m unittest discover -s Context/Tests -v
python3 -B Context/Pipelines/normalizer.py --audit-file Context/Samples/audit-samples.json
python3 -B Context/Pipelines/curation.py --source json --input-path Context/Samples/heritage-prose.json --dry-run
```

Normalize a single document in Python:

```python
from Context.Pipelines.normalizer import analyze_document, build_ganjina_record

result = analyze_document(raw_text, tier="web_refined")
if result.passed:
    record = build_ganjina_record(
        result=result,
        tier="web_refined",
        register="web_prose",
        domain="general",
        era="modern",
        source="example-source",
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
    ├── Pipelines/
    │   ├── normalizer.py
    │   ├── curation.py
    │   ├── webstream.py
    │   ├── benchmark.py
    │   ├── tokenizer.py
    │   ├── evaluate.py
    │   └── publisher.py
    ├── Tests/
    │   └── tests.py
    └── Samples/
        ├── audit-samples.json
        ├── heritage-prose.json
        └── urdu-idioms.json
```

---

## Licensing

- **Code and Pipelines:** Apache License 2.0 (see [LICENSE](LICENSE)).
- **Dataset Rows:** Every row in `Asadbuilds/GanjinaUrdu` retains its upstream `license` tag and `is_permissive` boolean flag.
