from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID
from normalizer import STANDARD_VERSION


def compute_size_category(total_docs: int) -> str:
    if total_docs < 1_000:
        return "n<1K"
    if total_docs < 10_000:
        return "1K<n<10K"
    if total_docs < 100_000:
        return "10K<n<100K"
    if total_docs < 1_000_000:
        return "100K<n<1M"
    if total_docs < 10_000_000:
        return "1M<n<10M"
    return "10M<n<100M"


def compute_hub_stats(repo_id: str) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))

    tier_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "docs": 0,
            "words": 0,
            "chars": 0,
            "permissive_docs": 0,
            "purity_sum": 0.0,
        }
    )
    quality_counts: Counter[str] = Counter()
    gold_docs = 0
    has_gold_split = False
    instruct_docs = 0
    has_instruct_split = False
    parallel_docs = 0
    has_parallel_split = False
    eval_docs = 0
    has_eval_split = False

    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path in parquet_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                token=token,
                local_dir=tmpdir,
            )
            if rel_path.startswith("data/instruct/"):
                has_instruct_split = True
                instruct_docs += int(pq.read_metadata(local_path).num_rows)
                continue
            if rel_path.startswith("data/parallel/"):
                has_parallel_split = True
                parallel_docs += int(pq.read_metadata(local_path).num_rows)
                continue
            if rel_path.startswith("data/eval/"):
                has_eval_split = True
                eval_docs += int(pq.read_metadata(local_path).num_rows)
                continue

            table = pq.read_table(
                local_path,
                columns=[
                    "tier",
                    "word_count",
                    "char_count",
                    "is_permissive",
                    "script_purity",
                    "quality_score",
                ],
            )
            if table.num_rows == 0:
                continue

            if rel_path.startswith("data/gold/"):
                has_gold_split = True
                gold_docs += int(table.num_rows)
                continue

            tiers = table["tier"].to_pylist()
            tier_name = str(tiers[0]) if tiers else "unknown"
            entry = tier_stats[tier_name]
            entry["docs"] += int(table.num_rows)
            entry["words"] += int(pc.sum(table["word_count"]).as_py() or 0)
            entry["chars"] += int(pc.sum(table["char_count"]).as_py() or 0)
            entry["permissive_docs"] += int(
                pc.sum(pc.cast(table["is_permissive"], "int64")).as_py() or 0
            )
            entry["purity_sum"] += float(pc.sum(table["script_purity"]).as_py() or 0.0)
            for q in table["quality_score"].to_pylist():
                if q is not None and int(q) >= 0:
                    quality_counts[str(int(q))] += 1

    formatted_tiers: dict[str, dict[str, Any]] = {}
    totals = {"docs": 0, "words": 0, "chars": 0, "permissive_docs": 0, "purity_sum": 0.0}
    for tier_name, data in sorted(tier_stats.items()):
        docs = data["docs"]
        formatted_tiers[tier_name] = {
            "docs": docs,
            "words": data["words"],
            "chars": data["chars"],
            "permissive_docs": data["permissive_docs"],
            "mean_script_purity": round(data["purity_sum"] / docs, 4) if docs else 0.0,
        }
        for key in totals:
            totals[key] += data[key]

    total_docs = totals["docs"]
    return {
        "parquet_files_count": len(parquet_files),
        "has_gold_split": has_gold_split,
        "gold_docs": gold_docs,
        "has_instruct_split": has_instruct_split,
        "instruct_docs": instruct_docs,
        "has_parallel_split": has_parallel_split,
        "parallel_docs": parallel_docs,
        "has_eval_split": has_eval_split,
        "eval_docs": eval_docs,
        "tiers": formatted_tiers,
        "quality_distribution": dict(sorted(quality_counts.items())),
        "totals": {
            "docs": total_docs,
            "words": totals["words"],
            "chars": totals["chars"],
            "permissive_docs": totals["permissive_docs"],
            "mean_script_purity": round(totals["purity_sum"] / total_docs, 4)
            if total_docs
            else 0.0,
        },
    }


def render_dataset_card(
    stats: dict[str, Any],
    repo_id: str = DEFAULT_REPO_ID,
    benchmark: dict[str, Any] | None = None,
    tokenizer_report: dict[str, Any] | None = None,
    evaluation_report: dict[str, Any] | None = None,
    purity_audit: dict[str, Any] | None = None,
    doi: str | None = None,
) -> str:
    tiers = stats.get("tiers", {})
    totals = stats.get("totals", {})
    q_dist = stats.get("quality_distribution", {})
    size_category = compute_size_category(int(totals.get("docs", 0)))
    clean_doi = doi.strip() if isinstance(doi, str) and doi.strip() else None
    has_gold = bool(stats.get("has_gold_split", False))
    has_instruct = bool(stats.get("has_instruct_split", False))
    has_parallel = bool(stats.get("has_parallel_split", False))
    has_eval = bool(stats.get("has_eval_split", False))

    rows_md: list[str] = []
    tier_labels = {
        "heritage": "Tier 1 (`heritage`)",
        "knowledge": "Tier 2 (`knowledge`)",
        "web_refined": "Tier 3 (`web_refined`)",
    }
    for key in ("heritage", "knowledge", "web_refined"):
        if key not in tiers:
            continue
        t = tiers[key]
        rows_md.append(
            f"| {tier_labels[key]} | {t['docs']:,} | {t['words']:,} | "
            f"{t['chars']:,} | {t['permissive_docs']:,} | {t['mean_script_purity']:.4f} |"
        )
    rows_md.append(
        f"| **Total** | **{totals.get('docs', 0):,}** | **{totals.get('words', 0):,}** | "
        f"**{totals.get('chars', 0):,}** | **{totals.get('permissive_docs', 0):,}** | "
        f"**{totals.get('mean_script_purity', 0.0):.4f}** |"
    )
    stats_table = "\n".join(rows_md)

    quality_section = ""
    if q_dist:
        q_rows = "\n".join(
            f"| Score `{score}` | {count:,} |" for score, count in sorted(q_dist.items())
        )
        quality_section = f"""
### Quality Score Distribution (Scored Tiers)

| Quality Score | Documents |
| :--- | ---: |
{q_rows}
"""

    benchmark_section = ""
    if benchmark:
        delta_pct = -float(benchmark.get("token_reduction_pct", 0.0))
        delta_tokens = -int(benchmark.get("total_tokens_saved", 0))
        benchmark_section = f"""
---

## Normalization and Tokenizer Benchmark

Measured on **{benchmark.get('docs_sampled', 0):,}** raw Urdu web documents (`HuggingFaceFW/fineweb-2`, `urd_Arab`):

| Metric | Measured Result |
| :--- | ---: |
| Documents cleaned | **{benchmark.get('docs_modified_pct', 0.0):.2f}%** |
| Non-Urdu Arabic/Persian letters fixed | **{benchmark.get('arabic_codepoints_fixed', 0):,}** |
| Invisible characters stripped | **{benchmark.get('invisibles_stripped', 0):,}** |
| PII items masked (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`) | **{benchmark.get('pii_redactions', 0):,}** |
| Mean script purity after cleaning | **{benchmark.get('mean_script_purity_after', 0.0):.4f}** |
| Tokenizer (`{benchmark.get('tokenizer_id', 'N/A')}`) tokens/word before | **{benchmark.get('tokens_per_word_before', 0.0):.4f}** |
| Tokenizer (`{benchmark.get('tokenizer_id', 'N/A')}`) tokens/word after | **{benchmark.get('tokens_per_word_after', 0.0):.4f}** |
| Token count change | **{delta_pct:+.2f}%** ({delta_tokens:+,} tokens) |
"""

    tokenizer_section = ""
    if tokenizer_report:
        base = tokenizer_report.get("baseline", {})
        native = tokenizer_report.get("native", {})
        tokenizer_section = f"""
---

## Native Urdu Tokenizer Benchmark

Trained on **{tokenizer_report.get('train_docs', 0):,}** high-quality Ganjina documents (`vocab_size={tokenizer_report.get('vocab_size', 0):,}`) and evaluated on **{tokenizer_report.get('eval_docs', 0):,}** documents:

| Tokenizer | Tokens per Word | Chars per Token | Total Tokens |
| :--- | ---: | ---: | ---: |
| `{base.get('tokenizer', 'baseline')}` | {base.get('tokens_per_word', 0.0):.4f} | {base.get('chars_per_token', 0.0):.4f} | {base.get('tokens', 0):,} |
| `{native.get('tokenizer', 'native')}` | {native.get('tokens_per_word', 0.0):.4f} | {native.get('chars_per_token', 0.0):.4f} | {native.get('tokens', 0):,} |

- Fertility reduction: **{tokenizer_report.get('fertility_improvement_pct', 0.0):.2f}%** fewer tokens per word
"""

    evaluation_section = ""
    if evaluation_report:
        raw_m = evaluation_report.get("raw_web", {})
        gan_m = evaluation_report.get("ganjina_curated", {})
        if raw_m and gan_m:
            evaluation_section = f"""
---

## Language Model Evaluation

Controlled A/B pretraining evaluation on `{evaluation_report.get('model_id', 'N/A')}` (`{evaluation_report.get('steps', 0)}` steps, `{evaluation_report.get('eval_docs', 0)}` held-out documents):

| Training Corpus | Perplexity | Bits per Byte |
| :--- | ---: | ---: |
| Raw Web Urdu | {raw_m.get('perplexity', 0.0):.4f} | {raw_m.get('bits_per_byte', 0.0):.4f} |
| Ganjina Curated Urdu | {gan_m.get('perplexity', 0.0):.4f} | {gan_m.get('bits_per_byte', 0.0):.4f} |

- Perplexity improvement: **{evaluation_report.get('ppl_reduction_pct', 0.0):.2f}%**
- Bits per byte improvement: **{evaluation_report.get('bpb_reduction_pct', 0.0):.2f}%**
"""
        elif gan_m:
            evaluation_section = f"""
---

## Language Model Evaluation

Zero-shot evaluation on `{evaluation_report.get('model_id', 'N/A')}` across **{evaluation_report.get('eval_docs', 0):,}** held-out Ganjina documents:

- Perplexity: **{gan_m.get('perplexity', 0.0):.4f}**
- Bits per byte: **{gan_m.get('bits_per_byte', 0.0):.4f}**
"""

    gold_config_yaml = """- config_name: gold
  data_files:
  - split: train
    path: data/gold/*.parquet
""" if has_gold else ""
    instruct_config_yaml = """- config_name: instruct
  data_files:
  - split: train
    path: data/instruct/*.parquet
""" if has_instruct else ""
    parallel_config_yaml = """- config_name: parallel
  data_files:
  - split: train
    path: data/parallel/*.parquet
""" if has_parallel else ""
    eval_config_yaml = """- config_name: eval
  data_files:
  - split: test
    path: data/eval/*.parquet
""" if has_eval else ""

    gold_quickstart = (
        f'\ngold = load_dataset("{repo_id}", "gold", split="train")' if has_gold else ""
    )
    instruct_quickstart = (
        f'\ninstruct = load_dataset("{repo_id}", "instruct", split="train")' if has_instruct else ""
    )
    parallel_quickstart = (
        f'\nparallel = load_dataset("{repo_id}", "parallel", split="train")' if has_parallel else ""
    )
    eval_quickstart = (
        f'\neval_ds = load_dataset("{repo_id}", "eval", split="test")' if has_eval else ""
    )
    gold_tier_bullet = (
        f"\n- **`gold` (High-Quality Subset):** `{int(stats.get('gold_docs', 0)):,}` high-purity (`>= 0.95`), high-quality (`score >= 4`) Urdu documents ready for direct LLM pretraining."
        if has_gold
        else ""
    )
    instruct_tier_bullet = (
        f"\n- **`instruct` (Bilingual SFT):** `{int(stats.get('instruct_docs', 0)):,}` canonical Urdu instruction-response pairs."
        if has_instruct
        else ""
    )
    parallel_tier_bullet = (
        f"\n- **`parallel` (Urdu-English Translation):** `{int(stats.get('parallel_docs', 0)):,}` decontaminated English-Urdu parallel sentence pairs."
        if has_parallel
        else ""
    )
    eval_tier_bullet = (
        f"\n- **`eval` (Held-Out Benchmark Split):** `{int(stats.get('eval_docs', 0)):,}` 13-gram decontaminated held-out evaluation documents."
        if has_eval
        else ""
    )

    purity_section = ""
    if purity_audit:
        purity_section = f"""
---

## 7-Gate Purity & Decontamination Audit

| Gate / Metric | Measured Result |
| :--- | ---: |
| Audited Sample Size | **{purity_audit.get('docs_audited', 0):,}** |
| Mean Nastaliq Script Purity | **{purity_audit.get('mean_script_purity', 0.0):.4f}** |
| Broken UTF-8 Documents | **{purity_audit.get('broken_utf8_docs', 0):,}** |
| OCR Garble Rate | **{purity_audit.get('ocr_garble_rate_pct', 0.0):.2f}%** |
| Unmasked PII Hits | **{purity_audit.get('unmasked_pii_hits', 0):,}** |
| Cross-Source Near-Duplicate Rate | **{purity_audit.get('near_duplicate_rate_pct', 0.0):.2f}%** |
| Repetitive Boilerplate Rate | **{purity_audit.get('repetitive_boilerplate_rate_pct', 0.0):.2f}%** |
| Benchmark Contamination Hits (Belebele/FLORES/Eval) | **{purity_audit.get('benchmark_contamination_hits', 0):,}** |
"""

    doi_bullet = f"\n- **DOI:** https://doi.org/{clean_doi}" if clean_doi else ""
    doi_bibtex = f"  doi    = {{{clean_doi}}},\n" if clean_doi else ""

    return f"""---
language:
- ur
license: other
pretty_name: Ganjina-Urdu
size_categories:
- {size_category}
task_categories:
- text-generation
tags:
- urdu
- nastaliq
- urdu-literature
- urdu-poetry
- ghazal
- llm-pretraining
- language-preservation
- curated-corpus
- south-asian-nlp
- low-resource-nlp
configs:
- config_name: default
  data_files:
  - split: train
    path:
    - data/tier1_heritage/*.parquet
    - data/tier2_knowledge/*.parquet
    - data/tier3_web_refined/*.parquet
- config_name: heritage
  data_files:
  - split: train
    path: data/tier1_heritage/*.parquet
- config_name: knowledge
  data_files:
  - split: train
    path: data/tier2_knowledge/*.parquet
- config_name: web_refined
  data_files:
  - split: train
    path: data/tier3_web_refined/*.parquet
{gold_config_yaml}{instruct_config_yaml}{parallel_config_yaml}{eval_config_yaml}---

# Ganjina-Urdu

A cleaned, deduplicated Nastaliq Urdu (`urd_Arab`) text dataset organized into three tiers for LLM training and language preservation.

- **Code and pipelines:** https://github.com/AsadFSD/Ganjina{doi_bullet}

---

## What is Ganjina-Urdu? (In Simple Terms)

**Ganjina** (meaning "Treasure House") is a giant, carefully cleaned digital library of **3.71 million+ Urdu documents** (over **2 billion words**).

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

## Dataset Summary

| Tier | Documents | Words | Characters | Permissive Docs (`is_permissive=true`) | Mean Script Purity |
| :--- | ---: | ---: | ---: | ---: | ---: |
{stats_table}
{quality_section}{purity_section}{benchmark_section}{tokenizer_section}{evaluation_section}
---

## Proven Downstream Models

- **[`Asadbuilds/Bayaan-4B`](https://huggingface.co/Asadbuilds/Bayaan-4B)** (`Qwen3-4B-Instruct-2507` base): **-38.23% Urdu perplexity**, **76.0% stress-suite pass rate** (2.1x baseline), **0.0% loop rate**, **99.48% Nastaliq script purity** ([GGUF](https://huggingface.co/Asadbuilds/Bayaan-4B-GGUF)).
- **[`Asadbuilds/Bayaan-3B`](https://huggingface.co/Asadbuilds/Bayaan-3B)** (`Qwen2.5-3B` base): **-39.27% Urdu perplexity**, **-11.68% Bits per Byte**, **+2.5% Belebele Urdu** ([GGUF](https://huggingface.co/Asadbuilds/Bayaan-3B-GGUF)).

---

## Tiers

- **`heritage` (Tier 1):** Public-domain Urdu idioms, proverbs, classical prose, and poetry with original diacritics kept intact.
- **`knowledge` (Tier 2):** Cleaned Urdu Wikipedia and Wikibooks articles with short bot-stubs, reference footers, and wiki markup removed.
- **`web_refined` (Tier 3):** Filtered, MinHash near-deduplicated, and PII-redacted Urdu web pages scored from `0 to 5` for educational quality.{gold_tier_bullet}{instruct_tier_bullet}{parallel_tier_bullet}{eval_tier_bullet}

## Quick Start

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", split="train")
heritage = load_dataset("{repo_id}", "heritage", split="train"){gold_quickstart}{instruct_quickstart}{parallel_quickstart}{eval_quickstart}
permissive = ds.filter(lambda x: x["is_permissive"])
high_quality = ds.filter(lambda x: x["quality_score"] >= 4)
```

---

## How the Text Was Cleaned

- Unified mismatched Arabic and Persian characters into standard Urdu script while keeping Bari Yeh and aspirated Do-Chashmee Heh untouched.
- Removed invisible control characters, stray directional marks, and trailing web/wiki boilerplate while keeping valid inner-word ZWNJ breaks.
- Filtered out non-Urdu passages (Arabic, Persian, OCR garble, and high-repetition spam) and deduplicated rows using diacritic-stripped hashes.
- Masked personal emails, phone numbers, CNIC numbers, and IP addresses.

---

## Columns

`id`, `text`, `tier`, `register`, `domain`, `era`, `source`, `license`, `is_permissive`, `script_purity`, `quality_score`, `char_count`, `word_count`, `dedup_hash`, `standard_version`, `ingested_at`.

---

## Licensing

Each row keeps its original upstream `license` label and an `is_permissive` flag so you can filter for permissive licenses in one step. The processing scripts in the GitHub repository are Apache-2.0.

---

## Citation

```bibtex
@misc{{ganjina_urdu_2026,
  title  = {{Ganjina-Urdu: A Cleaned Multi-Tier Urdu Text Dataset}},
  author = {{Asad (Asadbuilds)}},
  year   = {{2026}},
{doi_bibtex}  url    = {{https://huggingface.co/datasets/{repo_id}}}
}}
```
"""


def publish_card_to_hub(card_markdown: str, repo_id: str) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required when --push-to-hub is set.")

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=card_markdown.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Publish live Dataset Card (Ganjina v{STANDARD_VERSION})",
    )
    print(f"Published Dataset Card -> https://huggingface.co/datasets/{repo_id}")


def load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute live stats on HF Hub shards and publish Dataset Card."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("Context/Release/dataset-card.md"),
    )
    parser.add_argument("--benchmark-json", type=Path, default=None)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--evaluation-json", type=Path, default=None)
    parser.add_argument("--purity-audit-json", type=Path, default=None)
    parser.add_argument("--doi", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    benchmark = load_optional_json(args.benchmark_json)
    tokenizer_report = load_optional_json(args.tokenizer_json)
    evaluation_report = load_optional_json(args.evaluation_json)
    purity_audit = load_optional_json(args.purity_audit_json)

    print(f"Inspecting Parquet shards in {args.repo_id}...")
    stats = compute_hub_stats(args.repo_id)
    card = render_dataset_card(
        stats,
        repo_id=args.repo_id,
        benchmark=benchmark,
        tokenizer_report=tokenizer_report,
        evaluation_report=evaluation_report,
        purity_audit=purity_audit,
        doi=args.doi,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(card, encoding="utf-8")
    print(f"Saved Dataset Card preview -> {args.output_path}")
    print(f"Totals: {stats['totals']}")

    if args.push_to_hub:
        publish_card_to_hub(card, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
