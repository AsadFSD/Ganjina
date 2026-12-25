# Ganjina (Ganjina-Urdu)

**An Open Corpus, Normalization Standard, and Language Preservation Project for Urdu AI.**

- **GitHub Repository:** https://github.com/AsadFSD/Ganjina
- **Hugging Face Dataset:** https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu
- **Live Corpus Size:** `3,716,866` pretrain documents / `2,017,471,808` words (`2.02B`) / `9,576,854,372` characters (`9.58B`) (`97.05%` permissive, `0.9883` mean script purity), plus `1,000,000` `gold`, `500,000` `parallel`, `148,232` `instruct`, and `5,000` `eval` splits
- **Pipeline Version:** `3.0.0`

---

## In Simple Terms (For Non-Technical Readers)

**Ganjina** (meaning "Treasure House") is a giant, carefully cleaned digital library of **over 3.71 million Urdu documents** and **2 billion+ words**.

- **What is inside:** Classical Urdu books and poetry, Urdu Wikipedia and textbooks, clean Urdu news and web articles, Urdu question-and-answer pairs, and half a million English-Urdu translation pairs.
- **Why it matters:** Raw Urdu text on the internet is often messy. It mixes up Arabic and Persian letters, repeats the same text over and over, or accidentally leaks personal phone numbers, emails, and CNIC numbers. Ganjina fixes all of that automatically so AI models can learn clear, natural Urdu.
- **Who it is for:** AI builders, university researchers, students, and anyone working to keep the Urdu language thriving in the digital age.

---

## Version Comparison (v1.0 vs v2.5 vs v3.0)

| Feature | v1.0 (Initial Seed) | v2.5 (Multi-Tier Release) | v3.0 (Current Standard) |
| :--- | :--- | :--- | :--- |
| **Pretrain Documents** | ~100,000 | 1,672,598 | **3,716,866** |
| **Total Words** | ~45M | 894,537,305 | **2,017,471,808 (2.02B)** |
| **Total Characters** | ~210M | 4,253,321,097 | **9,576,854,372 (9.58B)** |
| **Permissive License Share** | ~85% | 93.38% | **97.05% (3,607,212 docs)** |
| **Gold High-Quality Subset** | None | 250,000 docs | **1,000,000 docs** |
| **Instruction / Chat Split** | None | None | **148,232 Urdu pairs** |
| **English-Urdu Parallel Split** | None | None | **500,000 pairs** |
| **Held-Out Eval Benchmark** | None | None | **5,000 decontaminated docs** |
| **Deduplication** | Exact hash | Exact + Prefix | **Exact + Prefix + Cross-Source MinHash LSH (0.04% near-dup)** |
| **Safety & Verification** | PII masking | PII + GPU scoring + 32k Tokenizer | **7-Gate Purity Audit (0 broken UTF-8, 0.00% OCR garble, 0 unmasked PII) + 13-gram Decontamination** |
| **Proven Models** | None | None | **Bayaan-4B & Bayaan-3B** |

---

## All-in-One Dataset Structure (`Asadbuilds/GanjinaUrdu`)

| Config Name | Rows / Docs | Scope and Purpose |
| :--- | ---: | :--- |
| `default` (`train`) | **3,716,866** | Full 3-tier pretraining corpus (`heritage` + `knowledge` + `web_refined`), totaling `2,017,471,808` words and `9,576,854,372` characters (`97.05%` permissive). |
| `heritage` (Tier 1) | 22,034 | Human-typed, zero-OCR classical Urdu literature, Wikisource books, classical poetry, and CC0 idioms/proverbs with original diacritics preserved. |
| `knowledge` (Tier 2) | 87,676 | Cleaned Urdu Wikipedia articles and Urdu Wikibooks chapters with bot-stubs, citations, and wiki markup removed. |
| `web_refined` (Tier 3) | 3,607,156 | Filtered, MinHash near-deduplicated, PII-redacted Urdu web documents from FineWeb-2, HPLT 2.0 & 3.0, Sangraha, and MADLAD-400 scored `0 to 5`. |
| `gold` | **1,000,000** | Top-quality subset (`quality_score >= 4`, `script_purity >= 0.95`) ready for direct high-signal LLM pretraining. |
| `parallel` | **500,000** | Decontaminated English-Urdu parallel sentence pairs for translation and bilingual alignment. |
| `instruct` | **148,232** | Canonical Urdu instruction-response pairs for SFT and chat tuning. |
| `eval` (`test`) | **5,000** | 13-gram decontaminated held-out evaluation benchmark split. |

---

## Live v3.0 Verification & Benchmarks

### 7-Gate Purity & Decontamination Audit (`9,912` Randomly Sampled Pretrain Docs)

| Gate / Metric | Measured Result |
| :--- | ---: |
| Audited Sample Size | **9,912** |
| Mean Nastaliq Script Purity | **0.9879** |
| Broken UTF-8 Documents | **0** |
| OCR Garble Rate | **0.00%** |
| Unmasked PII Hits (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`) | **0** |
| Cross-Source Near-Duplicate Rate | **0.04%** |
| Repetitive Boilerplate Rate | **0.26%** |
| Domain Balance | `news` (3,584), `web_general` (3,016), `encyclopedia` (1,281), `religion_culture` (646), `dialogue` (637), `education_stem` (415), `literature` (333) |

### Native Nastaliq Urdu BPE Tokenizer (`v3.0.0`)

Trained on `500,000` Ganjina v3.0 documents (`vocab_size=32,768`) and evaluated on `2,000` documents (`773,107` words, `2,981,578` characters):

| Tokenizer | Tokens per Word | Chars per Token | Total Tokens |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen2.5-0.5B` | 2.7077 | 1.4243 | 2,093,356 |
| `Ganjina-Urdu-BPE-32768` | **1.6268** | **2.3707** | **1,257,683** |

- Fertility reduction: **`39.92%` fewer tokens per Urdu word**.

### Controlled A/B Language Model Evaluation (`v3.0.0`)

Continued pretraining on `Qwen/Qwen2.5-0.5B` (`300` steps per arm, evaluated on `200` held-out Ganjina documents):

| Training Corpus | Mean NLL | Perplexity | Bits per Byte |
| :--- | ---: | ---: | ---: |
| Raw Web Urdu | 4.4014 | 81.5645 | 2.6454 |
| Ganjina Curated Urdu | **4.3769** | **79.5928** | **2.6307** |

- Downstream improvement: **`2.42%` lower perplexity** and **`0.56%` lower bits per byte** in 300 steps.

### Proven Downstream Models

- **[`Asadbuilds/Bayaan-4B`](https://huggingface.co/Asadbuilds/Bayaan-4B)** (`Qwen3-4B-Instruct-2507` base): **-38.23% Urdu perplexity** (`74.02 -> 45.72`), **-11.19% BPB**, **76.0% stress-suite pass rate** (2.1x baseline), **80.0% clean EOS stop rate**, **0.0% loop rate**, **99.48% Nastaliq script purity** ([GGUF](https://huggingface.co/Asadbuilds/Bayaan-4B-GGUF)).
- **[`Asadbuilds/Bayaan-3B`](https://huggingface.co/Asadbuilds/Bayaan-3B)** (`Qwen2.5-3B` base): **-39.27% Urdu perplexity** (`71.49 -> 43.42`), **-11.68% BPB**, **+2.5% Belebele Urdu** ([GGUF](https://huggingface.co/Asadbuilds/Bayaan-3B-GGUF)).

---

## Normalization Standard (`v3.0.0`)

Implemented in [normalizer.py](Context/Pipelines/normalizer.py) and [qualityv3.py](Context/Pipelines/qualityv3.py):

- **Canonical Urdu Codepoints:** Maps Arabic Kaf (`U+0643`) to Urdu Keheh (`U+06A9`), Arabic Yeh and Alef Maksura (`U+064A` / `U+0649`) to Urdu Yeh (`U+06CC`), Arabic Heh (`U+0647`) to Urdu Gol Heh (`U+06C1`), Teh Marbuta (`U+0629`) to Urdu Teh Marbuta Goal (`U+06C3`), and Heh with Yeh Above (`U+06C0`) to Urdu Heh Goal with Hamza (`U+06C2`), while keeping Urdu Bari Yeh (`U+06D2`) and aspirated Do-Chashmee Heh (`U+06BE`) intact.
- **ZWNJ and Invisible Hygiene:** Strips BOM, soft hyphens, stray directional marks, and ZWJ while keeping valid inner-word ZWNJ (`U+200C`) morpheme joins.
- **Paragraph Boilerplate & MinHash LSH Dedup:** Strips repeated navigation/cookie boilerplate, deduplicates across sources using vectorized 64-permutation MinHash LSH, and removes 13-gram benchmark overlaps against Belebele, FLORES, and `eval`.
- **Script Purity, Language ID, and OCR Gate:** Filters out Arabic, Persian, regional-script leakage, repeated-line spam, and OCR single-letter garble (`ocr_garble_detected`).
- **PII Redaction:** Replaces emails, Pakistani and international phone numbers, CNIC numbers, and IPv4 addresses with typed placeholders (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`).

---

## Pipeline Modules (`v3.0.0`)

- [normalizer.py](Context/Pipelines/normalizer.py): Text normalization, poetry cleanup (`clean_poetry_text`), purity filtering, OCR garble detection, PII redaction, and classical text chunking.
- [qualityv3.py](Context/Pipelines/qualityv3.py): Vectorized MinHash LSH near-deduplication, paragraph boilerplate stripping, 13-gram benchmark decontamination, Urdu-Edu 0-to-5 scoring, domain tagging, and 7-gate purity auditing.
- [splitsv3.py](Context/Pipelines/splitsv3.py): Resumable builders for `eval`, `instruct`, `parallel`, and `gold` (1M) splits with Google Drive checkpointing.
- [scrubv3.py](Context/Pipelines/scrubv3.py): Resumable Hub scrubber removing reversed RTL OCR, fragmented OCR, and non-Urdu language leakage across existing shards.
- [curation.py](Context/Pipelines/curation.py): Tier 1 and Tier 2 curation from local JSON, plain-text book directories (`textdir`), Wikimedia `.xml.bz2` dumps (`urwikisource`, `urwikibooks`), Urdu poetry/ghazals/shers, and Wikipedia.
- [webstream.py](Context/Pipelines/webstream.py): Resumable streaming Tier 3 curation (`FineWeb-2`, `HPLT 3.0`, `Sangraha`, `MADLAD-400`, `CulturaX`), cross-source Hub deduplication, L4 GPU quality scoring, and auto-shard detection.
- [benchmark.py](Context/Pipelines/benchmark.py): Measures normalization cleanup rates and compares LLM tokenizer fertility before and after normalization.
- [tokenizer.py](Context/Pipelines/tokenizer.py): Trains a native `32,768`-vocab Byte-Level BPE Nastaliq Urdu tokenizer directly on Ganjina and benchmarks it against multilingual tokenizers.
- [evaluate.py](Context/Pipelines/evaluate.py): Runs held-out causal LM perplexity and bits-per-byte evaluation, including controlled A/B continued pre-training checks comparing raw web Urdu against Ganjina curated Urdu.
- [publisher.py](Context/Pipelines/publisher.py): Aggregates live shard statistics across Hugging Face Hub and publishes the Dataset Card with purity audit, tokenizer, and LM evaluation tables.

---

## Quick Start

Load any split from Hugging Face:

```python
from datasets import load_dataset

ds = load_dataset("Asadbuilds/GanjinaUrdu", split="train")
gold = load_dataset("Asadbuilds/GanjinaUrdu", "gold", split="train")
instruct = load_dataset("Asadbuilds/GanjinaUrdu", "instruct", split="train")
parallel = load_dataset("Asadbuilds/GanjinaUrdu", "parallel", split="train")
heritage = load_dataset("Asadbuilds/GanjinaUrdu", "heritage", split="train")
eval_ds = load_dataset("Asadbuilds/GanjinaUrdu", "eval", split="test")

permissive = ds.filter(lambda x: x["is_permissive"])
high_quality = ds.filter(lambda x: x["quality_score"] >= 4)
```

Run the local test suite and sample audits:

```bash
python3 -B -m unittest discover -s Context/Tests -v
python3 -B Context/Pipelines/normalizer.py --audit-file Context/Samples/audit-samples.json
python3 -B Context/Pipelines/curation.py --source json --input-path Context/Samples/heritage-prose.json --dry-run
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
    │   ├── qualityv3.py
    │   ├── splitsv3.py
    │   ├── scrubv3.py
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
- **Dataset Rows:** Every row in `Asadbuilds/GanjinaUrdu` retains its original upstream `license` tag and `is_permissive` boolean flag.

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
