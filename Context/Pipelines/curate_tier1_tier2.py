"""Ganjina Tier 1 (Heritage) and Tier 2 (Knowledge) Curation Pipeline.

Designed for lightweight local testing (Python standard library only) and
full-scale streaming, Parquet sharding, and Hugging Face Hub uploads in
Google Colab Pro.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Iterator

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from ganjina_normalizer import (  # noqa: E402
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
)

DEFAULT_REPO_ID = "Asadbuilds/GanjinaUrdu"

# Wikimedia section headers that mark trailing reference/link blocks
_RE_WIKI_TRAILING_SECTION = re.compile(
    r"^\s*=*\s*(?:حوالہ\s*جات|مزید\s*دیکھیے|بیرونی\s*روابط|کتابیات|حواشی|"
    r"External\s+links|References|See\s+also)\s*=*\s*:?\s*$",
    re.IGNORECASE,
)
_RE_WIKI_NAMESPACE_LINE = re.compile(
    r"^\s*(?:زمرہ|تصویر|فائل|سانچہ|Category|File|Image)\s*:",
    re.IGNORECASE,
)
_RE_WIKI_INLINE_CITATIONS = re.compile(
    r"\[\s*(?:\d+|حوالہ\s*درکار|citation\s+needed)\s*\]",
    re.IGNORECASE,
)
_RE_WIKI_BOT_STUB = re.compile(
    r"(?:ایک\s+گاؤں\s+ہے\s+جو|ایک\s+آباد\s+مقام\s+ہے\s+جو|ایک\s+رہائشی\s+علاقہ\s+ہے\s+جو)"
)
_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")


@dataclass
class AuditSummary:
    """Aggregate audit metrics for a curation run."""

    source: str
    tier: str
    total_seen: int = 0
    total_passed: int = 0
    duplicates_dropped: int = 0
    total_rejected: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    total_chars: int = 0
    total_words: int = 0
    mean_script_purity: float = 0.0
    pass_rate: float = 0.0


def clean_wiki_text(text: str) -> str:
    """Remove trailing Wikimedia sections, namespace lines, and inline citations."""
    if not text:
        return ""

    kept_lines: list[str] = []
    for line in text.splitlines():
        if _RE_WIKI_TRAILING_SECTION.match(line):
            break
        if _RE_WIKI_NAMESPACE_LINE.match(line):
            continue
        cleaned_line = _RE_WIKI_INLINE_CITATIONS.sub("", line)
        cleaned_line = re.sub(r" {2,}", " ", cleaned_line).rstrip()
        kept_lines.append(cleaned_line)

    cleaned = "\n".join(kept_lines)
    return _RE_MULTI_NEWLINE.sub("\n\n", cleaned).strip()


def is_wiki_stub(text: str, min_chars: int = 250) -> bool:
    """Return True if a Wikimedia article appears to be a short or bot-generated stub."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True
    if len(stripped) < 400 and _RE_WIKI_BOT_STUB.search(stripped):
        return True
    return False


def resolve_wikimedia_config(dataset_id: str, fallback: str) -> str:
    """Pick the latest '*.ur' snapshot config on Hugging Face, with fallback."""
    from datasets import get_dataset_config_names  # Lazy cloud import

    try:
        configs = get_dataset_config_names(dataset_id)
        ur_configs = sorted(c for c in configs if c.endswith(".ur"))
        if ur_configs:
            return ur_configs[-1]
    except Exception:
        pass
    return fallback


def _extract_text_and_title(item: dict[str, Any]) -> tuple[str, str]:
    """Extract text and title across heterogeneous dataset column conventions."""
    raw_text = ""
    for key in ("text", "content", "poem", "ghazal", "poetry", "Content", "Poem", "Text"):
        val = item.get(key)
        if val:
            raw_text = str(val)
            break

    title = ""
    for key in ("title", "Title", "poet", "Poet"):
        val = item.get(key)
        if val:
            title = str(val).strip()
            break

    return raw_text, title


def curate_records(
    raw_items: Iterable[dict[str, Any]],
    source_name: str,
    default_tier: str,
    default_register: str,
    default_domain: str,
    default_era: str,
    default_license: str,
    default_is_permissive: bool,
    is_wiki: bool = False,
    min_chars: int | None = None,
    max_docs: int | None = None,
) -> tuple[list[dict[str, Any]], AuditSummary]:
    """Normalize, filter, deduplicate, and format raw documents into v1.0 schema records."""
    effective_min_chars = min_chars if min_chars is not None else (250 if is_wiki else 150)

    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    rejection_counter: Counter[str] = Counter()

    total_seen = 0
    duplicates_dropped = 0
    total_rejected = 0
    purity_sum = 0.0
    total_chars = 0
    total_words = 0

    for item in raw_items:
        if max_docs is not None and total_seen >= max_docs:
            break
        total_seen += 1

        raw_text, title = _extract_text_and_title(item)
        if title and not raw_text.lstrip().startswith(title):
            raw_text = f"{title}\n\n{raw_text}" if raw_text else title

        if is_wiki:
            raw_text = clean_wiki_text(raw_text)

        tier = str(item.get("tier", default_tier))
        result = analyze_document(
            raw_text,
            tier=tier,
            min_chars=effective_min_chars,
        )

        reasons = list(result.rejection_reasons)
        if is_wiki and result.passed and is_wiki_stub(result.normalized_text, effective_min_chars):
            reasons.append("wiki_bot_stub")

        if reasons:
            total_rejected += 1
            for reason in reasons:
                key = reason.split("(", 1)[0]
                rejection_counter[key] += 1
            continue

        if result.dedup_hash in seen_hashes:
            duplicates_dropped += 1
            continue
        seen_hashes.add(result.dedup_hash)

        record = build_ganjina_record(
            result=result,
            tier=tier,
            register=str(item.get("register", default_register)),
            domain=str(item.get("domain", default_domain)),
            era=str(item.get("era", default_era)),
            source=str(item.get("source", source_name)),
            license_name=str(item.get("license", default_license)),
            is_permissive=bool(item.get("is_permissive", default_is_permissive)),
            quality_score=int(item.get("quality_score", -1)),
        )
        records.append(record)
        purity_sum += result.script_purity
        total_chars += result.char_count
        total_words += result.word_count

    passed = len(records)
    summary = AuditSummary(
        source=source_name,
        tier=default_tier,
        total_seen=total_seen,
        total_passed=passed,
        duplicates_dropped=duplicates_dropped,
        total_rejected=total_rejected,
        rejection_counts=dict(rejection_counter),
        total_chars=total_chars,
        total_words=total_words,
        mean_script_purity=round(purity_sum / passed, 4) if passed else 0.0,
        pass_rate=round(passed / total_seen, 4) if total_seen else 0.0,
    )
    return records, summary


def get_pyarrow_schema() -> Any:
    """Return the strongly-typed 16-column PyArrow schema for Ganjina v1.0."""
    import pyarrow as pa  # Lazy cloud import

    return pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("tier", pa.string()),
            ("register", pa.string()),
            ("domain", pa.string()),
            ("era", pa.string()),
            ("source", pa.string()),
            ("license", pa.string()),
            ("is_permissive", pa.bool_()),
            ("script_purity", pa.float32()),
            ("quality_score", pa.int8()),
            ("char_count", pa.int32()),
            ("word_count", pa.int32()),
            ("dedup_hash", pa.string()),
            ("standard_version", pa.string()),
            ("ingested_at", pa.string()),
        ]
    )


def write_parquet_shards(
    records: list[dict[str, Any]],
    output_dir: Path,
    source_name: str,
    shard_size: int = 25000,
) -> list[Path]:
    """Write curated records to zstd-compressed Parquet shards."""
    import pyarrow as pa  # Lazy cloud import
    import pyarrow.parquet as pq  # Lazy cloud import

    output_dir.mkdir(parents=True, exist_ok=True)
    schema = get_pyarrow_schema()
    written_paths: list[Path] = []

    if not records:
        return written_paths

    for idx, start in enumerate(range(0, len(records), shard_size)):
        batch = records[start : start + shard_size]
        table = pa.Table.from_pylist(batch, schema=schema)
        shard_path = output_dir / f"{source_name}-{idx:05d}.parquet"
        pq.write_table(table, shard_path, compression="zstd")
        written_paths.append(shard_path)

    return written_paths


def upload_shards_to_hub(
    shard_paths: list[Path],
    repo_id: str,
    tier_dir: str,
) -> None:
    """Upload Parquet shards to Hugging Face Hub using HF_TOKEN from environment."""
    from huggingface_hub import HfApi  # Lazy cloud import

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required when --push-to-hub is set. "
            "Load it from Colab Secrets (never pass tokens as CLI flags)."
        )

    api = HfApi(token=token)
    for path in shard_paths:
        path_in_repo = f"data/{tier_dir}/{path.name}"
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add {path.name} (Ganjina v{STANDARD_VERSION})",
        )
        print(f"Uploaded -> {repo_id}:{path_in_repo}")


def _iter_wikimedia_stream(
    dataset_id: str, config_name: str | None = None
) -> Iterator[dict[str, Any]]:
    """Stream rows from a Hugging Face dataset (with optional config name)."""
    from datasets import load_dataset  # Lazy cloud import

    if config_name:
        ds = load_dataset(dataset_id, config_name, split="train", streaming=True)
    else:
        ds = load_dataset(dataset_id, split="train", streaming=True)
    for row in ds:
        yield dict(row)


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Curate Ganjina Tier 1 (Heritage) and Tier 2 (Knowledge) datasets."
    )
    parser.add_argument(
        "--source",
        choices=("urwiki", "urdu_poetry", "local_json"),
        required=True,
        help="Upstream source to curate.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Path to input JSON list (required when --source local_json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ganjina_out"),
        help="Output directory for Parquet shards and audit JSON.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=25000,
        help="Maximum rows per Parquet shard.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional cap on input documents (useful for dry-runs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run normalization and audit summary without writing Parquet or uploading.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push generated Parquet shards to Hugging Face Hub using HF_TOKEN env var.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Target Hugging Face dataset repository ID.",
    )
    args = parser.parse_args()

    min_chars: int | None = None
    if args.source == "local_json":
        if not args.input_file:
            parser.error("--input-file is required when --source local_json")
        raw_items = json.loads(args.input_file.read_text(encoding="utf-8"))
        source_name = args.input_file.stem
        default_tier = "heritage"
        default_register = "idiom"
        default_domain = "culture"
        default_era = "classical"
        default_license = "CC0-1.0"
        default_is_permissive = True
        is_wiki = False
        tier_dir = "tier1_heritage"
    elif args.source == "urdu_poetry":
        print("Streaming ReySajju742/Urdu-Poetry-Dataset...")
        raw_items = _iter_wikimedia_stream("ReySajju742/Urdu-Poetry-Dataset")
        source_name = "urdu_poetry"
        default_tier = "heritage"
        default_register = "poetry"
        default_domain = "literature"
        default_era = "classical"
        default_license = "unknown-open-hf"
        default_is_permissive = False
        is_wiki = False
        min_chars = 80
        tier_dir = "tier1_heritage"
    else:  # urwiki
        config = resolve_wikimedia_config("wikimedia/wikipedia", "20231101.ur")
        print(f"Streaming wikimedia/wikipedia ({config})...")
        raw_items = _iter_wikimedia_stream("wikimedia/wikipedia", config)
        source_name = "urwiki"
        default_tier = "knowledge"
        default_register = "encyclopedic"
        default_domain = "general"
        default_era = "modern"
        default_license = "CC-BY-SA-4.0"
        default_is_permissive = False
        is_wiki = True
        tier_dir = "tier2_knowledge"

    records, summary = curate_records(
        raw_items=raw_items,
        source_name=source_name,
        default_tier=default_tier,
        default_register=default_register,
        default_domain=default_domain,
        default_era=default_era,
        default_license=default_license,
        default_is_permissive=default_is_permissive,
        is_wiki=is_wiki,
        min_chars=min_chars,
        max_docs=args.max_docs,
    )

    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / f"{source_name}_audit.json"
    audit_path.write_text(
        json.dumps(asdict(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    shard_paths = write_parquet_shards(
        records=records,
        output_dir=args.output_dir,
        source_name=source_name,
        shard_size=args.shard_size,
    )
    print(f"Wrote {len(shard_paths)} Parquet shard(s) to {args.output_dir}")

    if args.push_to_hub and shard_paths:
        upload_shards_to_hub(
            shard_paths=shard_paths,
            repo_id=args.repo_id,
            tier_dir=tier_dir,
        )


if __name__ == "__main__":
    _run_cli()
