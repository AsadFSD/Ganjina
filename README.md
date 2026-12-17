# Ganjina (Ganjina-Urdu)

**An Open Corpus, Normalization Standard, and Language Preservation Project for Urdu AI.**

- **GitHub Repository:** https://github.com/AsadFSD/Ganjina
- **Hugging Face Dataset:** https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu
- **Live Corpus Size:** 1,647,885 documents / 887,499,043 words / 4,222,821,246 characters across 70 canonical Parquet shards (94.62% permissive, 0.9921 mean script purity), plus a 250,000-document gold subset (10 shards, 0.9968 purity)
- **Pipeline Version:** `2.5.0`

---

## Mission

**Ganjina** (meaning "Treasure House") addresses two core gaps in Urdu Natural Language Processing:

1. **AI Training Readiness:** Raw Urdu web dumps mix Arabic and Persian Unicode codepoints, drop or corrupt ZWNJ spacing, leak PII, and include repetitive crawl spam. Ganjina normalizes, deduplicates, license-tags, and quality-scores Nastaliq (`urd_Arab`) text so it is ready for tokenizer training, pre-training, and fine-tuning.
2. **Language Preservation:** Web crawls heavily favor translated news blurbs. Ganjina separates verified public-domain heritage prose, classical poetry, idioms, and proverbs from educational reference text and refined web crawl data.

---

## Three-Tier Architecture (`Asadbuilds/GanjinaUrdu`)

| Tier | Config Name | Live Docs | Scope and Purpose | Diacritic Policy |
| :--- | :--- | ---: | :--- | :--- |
| **Tier 1** | `heritage` | 224 | Live: 50 CC0 Urdu idioms and proverbs, 6 CC0 classical prose passages, and 168 classical poems. Supported in `v2.0.0`: classical prose book chunking (`textdir`). | Original *aerab* preserved in `text`; stripped keys used for deduplication. |
| **Tier 2** | `knowledge` | 88,497 | Live: cleaned Urdu Wikipedia encyclopedic articles. Supported in `v2.0.0`: Urdu Wikibooks ingestion. | Minimal valid *aerab* preserved; stacked noise stripped. |
| **Tier 3** | `web_refined` | 1,559,164 | Live: filtered, deduplicated, PII-redacted Urdu web documents from FineWeb-2 (1,000,000), HPLT 2.0 (500,000), and MADLAD-400 (59,164) scored from `0 to 5`. Supported in `v2.0.0`: CulturaX and `gold` split export. | Minimal valid *aerab* preserved; stacked noise stripped. |
| **Gold Subset** | `gold` | 250,000 | Live high-signal pretraining subset (`quality_score >= 4`, `script_purity >= 0.95`, `0.9968` purity) in `data/gold/`. | Minimal valid *aerab* preserved; stacked noise stripped. |

Every row includes explicit `source`, `license`, and `is_permissive` metadata (`1,559,220` permissive documents / `94.62%` of the canonical 3-tier corpus).

---

## Live Dataset Statistics (`Asadbuilds/GanjinaUrdu`)

### Dataset Summary

| Tier | Config | Shards | Documents | Words | Characters | Permissive Docs (`is_permissive=true`) | Mean Script Purity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 1** | `heritage` | 3 | 224 | 46,392 | 204,367 | 56 | 0.9520 |
| **Tier 2** | `knowledge` | 4 | 88,497 | 33,575,724 | 162,222,842 | 0 | 0.9795 |
| **Tier 3** | `web_refined` | 63 | 1,559,164 | 853,876,927 | 4,060,394,037 | 1,559,164 | 0.9928 |
| **Total** | `default` | **70** | **1,647,885** | **887,499,043** | **4,222,821,246** | **1,559,220 (94.62%)** | **0.9921** |

Dedicated `gold` config (`data/gold/`): `10` shards | `250,000` documents (`127,834` Score 4 + `122,166` Score 5) | `114,525,355` words | `546,106,088` characters | `100%` permissive | `0.9968` mean script purity (`80` Parquet shards total on Hugging Face).

Live Tier 3 source breakdown (`63` shards total):

- `FineWeb-2 (urd_Arab)`: `1,000,000` documents across `40` shards (`ODC-By-1.0`)
- `HPLT 2.0 (urd_Arab)`: `500,000` documents across `20` shards (`CC0-1.0`)
- `MADLAD-400 (ur clean)`: `59,164` documents across `3` shards (`ODC-By-1.0`)

### Quality Score Distribution (Scored Tiers)

| Quality Score | Documents |
| :--- | ---: |
| Score 2 | 175,095 |
| Score 3 | 446,385 |
| Score 4 | 574,761 |
| Score 5 | 362,979 |

Total scored documents: `1,559,220` (`937,740` documents scored `4` or `5`).

### Normalization and Tokenizer Benchmark

Measured on `2,000` raw Urdu web documents from `HuggingFaceFW/fineweb-2` (`urd_Arab`):

| Metric | Measured Result |
| :--- | ---: |
| Documents cleaned | 64.05% |
| Non-Urdu Arabic/Persian letters fixed | 54,416 |
| Invisible characters stripped | 0 |
| PII items masked (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`) | 43 |
| Mean script purity after cleaning | 0.9862 |
| Tokenizer (`Qwen/Qwen2.5-0.5B`) tokens/word before | 3.0370 |
| Tokenizer (`Qwen/Qwen2.5-0.5B`) tokens/word after | 3.0788 |
| Token count change | +0.47% (+16,455 tokens) |

### Native Nastaliq Urdu BPE Tokenizer Benchmark (`v2.0.0`)

Trained on `250,000` high-quality Ganjina documents (`vocab_size=32,768`) and evaluated on `2,000` Ganjina documents (`863,215` words, `4,118,256` characters):

| Tokenizer | Tokens per Word | Chars per Token | Total Tokens |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen2.5-0.5B` | 3.1286 | 1.5249 | 2,700,687 |
| `Ganjina-Urdu-BPE-32768` | 1.1638 | 4.0995 | 1,004,586 |

- Fertility reduction: **`62.80%` fewer tokens per Urdu word** (`2.69x` compression gain). On the separate `2,000`-doc FineWeb-2 web audit, `Ganjina-Urdu-BPE-32768` likewise reduced tokenization from `3.0788` to `1.1945` tokens/word (`3,493,115` to `1,355,259` tokens, `61.20%` reduction).

### Controlled A/B Language Model Evaluation (`v2.0.0`)

Continued pre-training on `Qwen/Qwen2.5-0.5B` (`300` steps each, `5,000` training documents per arm, evaluated on `200` leak-free held-out `heritage` and `knowledge` documents):

| Training Corpus | Mean NLL | Perplexity | Bits per Byte |
| :--- | ---: | ---: | ---: |
| Raw Web Urdu (`FineWeb-2 urd_Arab`) | 2.5590 | 12.9224 | 1.4210 |
| Ganjina Curated Urdu | 2.3904 | 10.9183 | 1.3274 |

- Downstream improvement: **`15.51%` lower perplexity** and **`6.59%` lower bits per byte** under identical model and optimizer settings.

---

## Normalization Standard (`v2.0.0`)

Implemented in [normalizer.py](Context/Pipelines/normalizer.py) using the Python standard library only:

- **Canonical Urdu Codepoints:** Maps Arabic Kaf (`U+0643`) to Urdu Keheh (`U+06A9`), Arabic Yeh and Alef Maksura (`U+064A` / `U+0649`) to Urdu Yeh (`U+06CC`), Arabic Heh (`U+0647`) to Urdu Gol Heh (`U+06C1`), Teh Marbuta (`U+0629`) to Urdu Teh Marbuta Goal (`U+06C3`), and Heh with Yeh Above (`U+06C0`) to Urdu Heh Goal with Hamza (`U+06C2`), while keeping Urdu Bari Yeh (`U+06D2`) and aspirated Do-Chashmee Heh (`U+06BE`) intact.
- **ZWNJ and Invisible Hygiene:** Strips BOM, soft hyphens, stray directional marks, and ZWJ while keeping valid inner-word ZWNJ (`U+200C`) morpheme joins.
- **Script Purity, Language ID, and OCR Gate:** Filters out Arabic, Persian, regional-script leakage, repeated-line spam, trailing boilerplate, and OCR single-letter garble (`ocr_garble_detected`).
- **Classical Book Chunking:** Splits long public-domain prose along paragraph and sentence boundaries (`chunk_classical_text`).
- **PII Redaction:** Replaces emails, Pakistani and international phone numbers, CNIC numbers, and IPv4 addresses with typed placeholders (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`).

---

## Pipeline Modules (`v2.5.0`)

- [normalizer.py](Context/Pipelines/normalizer.py): Text normalization, poetry cleanup (`clean_poetry_text`), purity filtering, OCR garble detection, PII redaction, and classical text chunking.
- [curation.py](Context/Pipelines/curation.py): Tier 1 and Tier 2 curation from local JSON, plain-text book directories (`textdir`), Wikimedia `.xml.bz2` dumps (`urwikisource`, `urwikibooks`), Urdu poetry/ghazals/shers, pre-1950 public-domain Archive.org books (`archive`), and Wikipedia.
- [webstream.py](Context/Pipelines/webstream.py): Streaming Tier 3 curation (`FineWeb-2`, `MADLAD-400`, `HPLT 2.0`, `CulturaX`), cross-source Hub deduplication, L4 GPU quality scoring, and `gold` (`quality_score >= 4`) split export.
- [benchmark.py](Context/Pipelines/benchmark.py): Measures normalization cleanup rates and compares LLM tokenizer fertility before and after normalization.
- [tokenizer.py](Context/Pipelines/tokenizer.py): Trains a native `32,768`-vocab Byte-Level BPE Nastaliq Urdu tokenizer directly on Ganjina and benchmarks it against multilingual tokenizers.
- [evaluate.py](Context/Pipelines/evaluate.py): Runs held-out causal LM perplexity and bits-per-byte evaluation, including controlled A/B continued pre-training checks comparing raw web Urdu against Ganjina curated Urdu.
- [publisher.py](Context/Pipelines/publisher.py): Aggregates live shard statistics across Hugging Face Hub and publishes the Dataset Card with benchmark, tokenizer, and LM evaluation tables.

---

## Quick Start

Load the dataset from Hugging Face:

```python
from datasets import load_dataset

ds = load_dataset("Asadbuilds/GanjinaUrdu", split="train")
heritage = load_dataset("Asadbuilds/GanjinaUrdu", "heritage", split="train")
gold = load_dataset("Asadbuilds/GanjinaUrdu", "gold", split="train")
permissive = ds.filter(lambda x: x["is_permissive"])
high_quality = ds.filter(lambda x: x["quality_score"] >= 4)
```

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

---

## Citation

```bibtex
@misc{ganjina_urdu_2026,
  title  = {Ganjina-Urdu: A Cleaned Multi-Tier Urdu Text Dataset},
  author = {Asad (Asadbuilds)},
  year   = {2026},
  url    = {https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu}
}
```
