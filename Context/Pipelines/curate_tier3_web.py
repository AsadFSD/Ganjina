"""Ganjina Tier 3 (Refined Open Web) Streaming Curation & Quality-Scoring Pipeline.

Streams open web Urdu corpora (HuggingFaceFW/fineweb-2 urd_Arab), applies
Ganjina Standard v1.0 normalization, PII redaction, two-stage deduplication,
and deterministic 0-5 educational/linguistic quality scoring, then writes and
uploads zstd Parquet shards directly to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Iterator

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curate_tier1_tier2 import DEFAULT_REPO_ID, get_pyarrow_schema  # noqa: E402
from ganjina_normalizer import (  # noqa: E402
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    strip_diacritics,
)

_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_SENTENCE_END = re.compile(r"[۔؟!]")


@dataclass
class Tier3AuditSummary:
    """Aggregate audit metrics for a Tier 3 streaming run."""

    source: str
    tier: str = "web_refined"
    total_seen: int = 0
    total_passed: int = 0
    exact_duplicates_dropped: int = 0
    near_duplicates_dropped: int = 0
    low_quality_dropped: int = 0
    total_rejected: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    quality_distribution: dict[str, int] = field(default_factory=dict)
    shards_written: int = 0
    total_chars: int = 0
    total_words: int = 0
    mean_script_purity: float = 0.0
    pass_rate: float = 0.0


def score_urdu_quality(
    text: str,
    script_purity: float,
    urdu_marker_hits: int,
) -> int:
    """Assign a deterministic 0-5 Urdu linguistic & educational quality score."""
    if not text or script_purity < 0.80:
        return 0

    urls = _RE_URL.findall(text)
    if len(urls) >= 4:
        return 0

    words = text.split()
    word_count = len(words)
    if word_count < 25:
        return 0

    digits = sum(1 for ch in text if ch.isdigit())
    digit_ratio = digits / max(len(text), 1)
    if digit_ratio > 0.15:
        return 1

    norm_words = [strip_diacritics(w) for w in words]
    ttr = len(set(norm_words)) / word_count

    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    avg_line_len = (
        sum(len(line) for line in non_empty_lines) / len(non_empty_lines)
        if non_empty_lines
        else 0.0
    )

    if ttr < 0.25 or (len(non_empty_lines) >= 6 and avg_line_len < 25):
        return 1

    sentence_marks = len(_RE_SENTENCE_END.findall(text))
    paragraphs = len([p for p in text.split("\n\n") if len(p.strip()) >= 60])

    if (
        word_count >= 220
        and script_purity >= 0.97
        and ttr >= 0.48
        and urdu_marker_hits >= 15
        and sentence_marks >= 4
        and paragraphs >= 2
        and len(urls) == 0
        and digit_ratio <= 0.04
    ):
        return 5

    if (
        word_count >= 120
        and script_purity >= 0.95
        and ttr >= 0.42
        and urdu_marker_hits >= 8
        and sentence_marks >= 2
        and digit_ratio <= 0.06
    ):
        return 4

    if (
        word_count >= 60
        and script_purity >= 0.90
        and ttr >= 0.35
        and urdu_marker_hits >= 4
        and sentence_marks >= 1
    ):
        return 3

    return 2


def compute_prefix_hash(text: str, prefix_len: int = 200) -> str:
    """Compute SHA-256 hex digest of the first prefix_len normalized characters."""
    cleaned = re.sub(r"\s+", " ", strip_diacritics(text)).strip()[:prefix_len]
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]


def _write_and_maybe_upload_shard(
    batch: list[dict[str, Any]],
    output_dir: Path,
    shard_idx: int,
    source_name: str,
    push_to_hub: bool,
    repo_id: str,
    cleanup_shards: bool,
) -> Path:
    """Write a single zstd Parquet shard and optionally upload it immediately."""
    import pyarrow as pa  # Lazy cloud import
    import pyarrow.parquet as pq  # Lazy cloud import

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / f"{source_name}-{shard_idx:05d}.parquet"
    table = pa.Table.from_pylist(batch, schema=get_pyarrow_schema())
    pq.write_table(table, shard_path, compression="zstd")

    if push_to_hub:
        from huggingface_hub import HfApi  # Lazy cloud import

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HF_TOKEN environment variable is required when --push-to-hub is set."
            )
        path_in_repo = f"data/tier3_web_refined/{shard_path.name}"
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(shard_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add {shard_path.name} (Ganjina Tier 3 v{STANDARD_VERSION})",
        )
        print(f"Uploaded -> {repo_id}:{path_in_repo} ({len(batch)} rows)")
        if cleanup_shards:
            shard_path.unlink(missing_ok=True)

    return shard_path


def _iter_fineweb2_urdu() -> Iterator[dict[str, Any]]:
    """Stream FineWeb-2 Nastaliq Urdu (urd_Arab) from Hugging Face."""
    from datasets import load_dataset  # Lazy cloud import

    ds = load_dataset(
        "HuggingFaceFW/fineweb-2",
        "urd_Arab",
        split="train",
        streaming=True,
    )
    for row in ds:
        yield dict(row)


def curate_tier3_stream(
    raw_items: Iterable[dict[str, Any]],
    output_dir: Path,
    source_name: str = "fineweb2_urd",
    min_chars: int = 200,
    min_quality: int = 2,
    max_docs: int | None = 100000,
    shard_size: int = 25000,
    dry_run: bool = False,
    push_to_hub: bool = False,
    repo_id: str = DEFAULT_REPO_ID,
    cleanup_shards: bool = False,
) -> tuple[list[dict[str, Any]], Tier3AuditSummary]:
    """Stream, normalize, deduplicate, quality-score, and shard Tier 3 web documents."""
    seen_exact: set[str] = set()
    seen_prefix: set[str] = set()
    rejection_counter: Counter[str] = Counter()
    quality_counter: Counter[str] = Counter()

    buffer: list[dict[str, Any]] = []
    dry_run_records: list[dict[str, Any]] = []

    total_seen = 0
    total_passed = 0
    exact_dups = 0
    near_dups = 0
    low_quality = 0
    total_rejected = 0
    purity_sum = 0.0
    total_chars = 0
    total_words = 0
    shards_written = 0

    for item in raw_items:
        if max_docs is not None and total_passed >= max_docs:
            break
        total_seen += 1

        raw_text = str(item.get("text", "") or "")
        result = analyze_document(raw_text, tier="web_refined", min_chars=min_chars)
        if not result.passed:
            total_rejected += 1
            for reason in result.rejection_reasons:
                rejection_counter[reason.split("(", 1)[0]] += 1
            continue

        if result.dedup_hash in seen_exact:
            exact_dups += 1
            continue
        prefix_hash = compute_prefix_hash(result.normalized_text)
        if prefix_hash in seen_prefix:
            near_dups += 1
            continue

        q_score = score_urdu_quality(
            result.normalized_text,
            result.script_purity,
            result.urdu_marker_hits,
        )
        if q_score < min_quality:
            low_quality += 1
            continue

        seen_exact.add(result.dedup_hash)
        seen_prefix.add(prefix_hash)

        record = build_ganjina_record(
            result=result,
            tier="web_refined",
            register="web_prose",
            domain=str(item.get("domain", "general")),
            era="modern",
            source=str(item.get("source", source_name)),
            license_name=str(item.get("license", "ODC-By-1.0")),
            is_permissive=bool(item.get("is_permissive", True)),
            quality_score=q_score,
        )

        total_passed += 1
        quality_counter[str(q_score)] += 1
        purity_sum += result.script_purity
        total_chars += result.char_count
        total_words += result.word_count

        if dry_run:
            dry_run_records.append(record)
        else:
            buffer.append(record)
            if len(buffer) >= shard_size:
                _write_and_maybe_upload_shard(
                    batch=buffer,
                    output_dir=output_dir,
                    shard_idx=shards_written,
                    source_name=source_name,
                    push_to_hub=push_to_hub,
                    repo_id=repo_id,
                    cleanup_shards=cleanup_shards,
                )
                shards_written += 1
                buffer.clear()

    if not dry_run and buffer:
        _write_and_maybe_upload_shard(
            batch=buffer,
            output_dir=output_dir,
            shard_idx=shards_written,
            source_name=source_name,
            push_to_hub=push_to_hub,
            repo_id=repo_id,
            cleanup_shards=cleanup_shards,
        )
        shards_written += 1
        buffer.clear()

    summary = Tier3AuditSummary(
        source=source_name,
        total_seen=total_seen,
        total_passed=total_passed,
        exact_duplicates_dropped=exact_dups,
        near_duplicates_dropped=near_dups,
        low_quality_dropped=low_quality,
        total_rejected=total_rejected,
        rejection_counts=dict(rejection_counter),
        quality_distribution=dict(sorted(quality_counter.items())),
        shards_written=shards_written,
        total_chars=total_chars,
        total_words=total_words,
        mean_script_purity=round(purity_sum / total_passed, 4) if total_passed else 0.0,
        pass_rate=round(total_passed / total_seen, 4) if total_seen else 0.0,
    )
    return dry_run_records, summary


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Curate Ganjina Tier 3 (Refined Open Web) from FineWeb-2 urd_Arab."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ganjina_out/tier3"),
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
        default=100000,
        help="Target number of curated passing documents to collect.",
    )
    parser.add_argument(
        "--min-quality",
        type=int,
        default=2,
        help="Minimum quality score (0-5) required for inclusion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run audit without writing Parquet or uploading.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload each Parquet shard immediately using HF_TOKEN env var.",
    )
    parser.add_argument(
        "--cleanup-shards",
        action="store_true",
        help="Delete local shard file immediately after successful Hub upload.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Target Hugging Face dataset repository ID.",
    )
    args = parser.parse_args()

    print("Streaming HuggingFaceFW/fineweb-2 (urd_Arab)...")
    _, summary = curate_tier3_stream(
        raw_items=_iter_fineweb2_urdu(),
        output_dir=args.output_dir,
        source_name="fineweb2_urd",
        min_quality=args.min_quality,
        max_docs=args.max_docs,
        shard_size=args.shard_size,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
        repo_id=args.repo_id,
        cleanup_shards=args.cleanup_shards,
    )

    summary_json = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    print(summary_json)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "tier3_audit.json").write_text(summary_json, encoding="utf-8")


if __name__ == "__main__":
    _run_cli()
