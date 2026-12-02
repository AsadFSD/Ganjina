"""Ganjina Phase 5 — Live Shard Inspector & Hugging Face Dataset Card Publisher.

Inspects all Parquet shards currently hosted in a Hugging Face dataset repo,
computes live per-tier corpus statistics, renders a Hugging Face Dataset Card
(README.md) with Dataset Viewer configs, and pushes it to the Hub.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curate_tier1_tier2 import DEFAULT_REPO_ID  # noqa: E402
from ganjina_normalizer import STANDARD_VERSION  # noqa: E402


def compute_hub_stats(repo_id: str) -> dict[str, Any]:
    """Download Parquet shards from Hugging Face Hub to temp dir and aggregate stats."""
    from huggingface_hub import HfApi, hf_hub_download  # Lazy cloud import
    import pyarrow.compute as pc  # Lazy cloud import
    import pyarrow.parquet as pq  # Lazy cloud import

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

    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path in parquet_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                token=token,
                local_dir=tmpdir,
            )
            table = pq.read_table(
                local_path,
                columns=["tier", "word_count", "char_count", "is_permissive", "script_purity"],
            )
            if table.num_rows == 0:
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
        "tiers": formatted_tiers,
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


def render_dataset_card(stats: dict[str, Any], repo_id: str = DEFAULT_REPO_ID) -> str:
    """Render a complete Hugging Face Dataset Card (README.md) with YAML configs."""
    tiers = stats.get("tiers", {})
    totals = stats.get("totals", {})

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

    return f"""---
language:
- ur
license: other
pretty_name: Ganjina-Urdu (گنجینہ)
task_categories:
- text-generation
tags:
- urdu
- nastaliq
- llm-pretraining
- language-preservation
- curated-corpus
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*/*.parquet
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
---

# Ganjina-Urdu (`گنجینہ`) — An Open Standard Corpus for Urdu AI & Language Preservation

**Ganjina** (*گنجینہ* — *"Treasure House"*) is a standardized, multi-tier Nastaliq Urdu (`urd_Arab`) dataset built to solve two gaps in Urdu NLP: noisy/inconsistent web corpora and the under-representation of authentic literary and idiomatic Urdu.

- **GitHub Specification & Pipelines:** https://github.com/AsadFSD/Ganjina
- **Standard Version:** `v{STANDARD_VERSION}`

---

## Live Corpus Statistics

| Tier | Documents | Words | Characters | Permissive Docs (`is_permissive=true`) | Mean Script Purity |
| :--- | ---: | ---: | ---: | ---: | ---: |
{stats_table}

---

## Three-Tier Architecture & Usage

- **`heritage` (Tier 1):** Public-domain classical Urdu literature, historical prose, poetry, and curated Urdu idioms (*muhawaray*) & proverbs (*zarb-ul-amsal*). Authentic diacritics (*aerab*) preserved.
- **`knowledge` (Tier 2):** Cleaned Urdu Wikipedia and open educational/public-domain knowledge texts with bot-stubs removed.
- **`web_refined` (Tier 3):** Filtered, deduplicated, PII-redacted Urdu web text graded with a deterministic `0–5` quality score.

```python
from datasets import load_dataset

# Load the full corpus
ds = load_dataset("{repo_id}", split="train")

# Load a specific tier
heritage = load_dataset("{repo_id}", "heritage", split="train")

# Filter for permissive-only licenses (CC0 / Public Domain / ODC-By)
permissive = ds.filter(lambda x: x["is_permissive"])

# Filter Tier 3 for high educational/linguistic quality (score >= 4)
high_quality = ds.filter(lambda x: x["quality_score"] >= 4)
```

---

## Ganjina Standard `v{STANDARD_VERSION}` Guarantees

1. **Canonical Urdu Unicode:** Maps Arabic/Persian codepoints (`ك` → `ک`, `ي/ى` → `ی`, `ه` → `ہ`, `ة` → `ۃ`, `ۀ` → `ۂ`) while strictly preserving Bari Yeh (`ے`) and Do-Chashmee Heh (`ھ`) for aspirated consonants (`بھ`, `پھ`, `تھ`, `ٹھ`, `جھ`, `چھ`, `دھ`, `ڈھ`, `کھ`, `گھ`).
2. **ZWNJ & Invisible Hygiene:** Strips BOM, soft hyphens, and stray bidi overrides while retaining valid inner-word ZWNJ boundaries (`خوب‌صورت`, `می‌ں`).
3. **Language Purity & Dedup:** Filters non-Urdu Arabic/Persian/regional leakage and computes diacritic-stripped `dedup_hash` keys.
4. **PII Redaction:** Masks emails, phone numbers, Pakistani CNIC patterns, and IPv4 addresses prior to upload.

---

## Schema (`16` Columns)

`id`, `text`, `tier`, `register`, `domain`, `era`, `source`, `license`, `is_permissive`, `script_purity`, `quality_score`, `char_count`, `word_count`, `dedup_hash`, `standard_version`, `ingested_at`.

---

## Licensing & Ethics

Each row explicitly carries its verified upstream `license` and `is_permissive` flag. Code and normalization specifications are Apache-2.0. Pirated books, paywalled news scrapes, and unconsented personal social media dumps are excluded.

---

## Citation

```bibtex
@misc{{ganjina_urdu_2026,
  title        = {{Ganjina-Urdu: An Open Standard Corpus and Normalization Specification for Urdu AI and Language Preservation}},
  author       = {{Ganjina Contributors}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{repo_id}}}}},
  note         = {{Standard v{STANDARD_VERSION}}}
}}
```
"""


def publish_card_to_hub(card_markdown: str, repo_id: str) -> None:
    """Upload README.md Dataset Card to Hugging Face Hub using HF_TOKEN env var."""
    from huggingface_hub import HfApi  # Lazy cloud import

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


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Compute live stats on HF Hub shards and publish Dataset Card."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("Context/Release/HF_README.md"),
    )
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    print(f"Inspecting Parquet shards in {args.repo_id}...")
    stats = compute_hub_stats(args.repo_id)
    card = render_dataset_card(stats, repo_id=args.repo_id)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(card, encoding="utf-8")
    print(f"Saved Dataset Card preview -> {args.output_path}")
    print(f"Totals: {stats['totals']}")

    if args.push_to_hub:
        publish_card_to_hub(card, repo_id=args.repo_id)


if __name__ == "__main__":
    _run_cli()
