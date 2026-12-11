from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterable, Iterator

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from normalizer import (
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    chunk_classical_text,
)

DEFAULT_REPO_ID = "Asadbuilds/GanjinaUrdu"

WIKI_TRAILING_SECTION_RE = re.compile(
    r"^\s*=*\s*(?:حوالہ\s*جات|مزید\s*دیکھیے|بیرونی\s*روابط|کتابیات|حواشی|"
    r"External\s+links|References|See\s+also)\s*=*\s*:?\s*$",
    re.IGNORECASE,
)
WIKI_NAMESPACE_LINE_RE = re.compile(
    r"^\s*(?:زمرہ|تصویر|فائل|سانچہ|Category|File|Image)\s*:",
    re.IGNORECASE,
)
WIKI_INLINE_CITATIONS_RE = re.compile(
    r"\[\s*(?:\d+|حوالہ\s*درکار|citation\s+needed)\s*\]",
    re.IGNORECASE,
)
WIKI_BOT_STUB_RE = re.compile(
    r"(?:ایک\s+گاؤں\s+ہے\s+جو|ایک\s+آباد\s+مقام\s+ہے\s+جو|ایک\s+رہائشی\s+علاقہ\s+ہے\s+جو)"
)
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class AuditSummary:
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
    if not text:
        return ""

    kept_lines: list[str] = []
    for line in text.splitlines():
        if WIKI_TRAILING_SECTION_RE.match(line):
            break
        if WIKI_NAMESPACE_LINE_RE.match(line):
            continue
        cleaned_line = WIKI_INLINE_CITATIONS_RE.sub("", line)
        cleaned_line = re.sub(r" {2,}", " ", cleaned_line).rstrip()
        kept_lines.append(cleaned_line)

    cleaned = "\n".join(kept_lines)
    return MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def is_wiki_stub(text: str, min_chars: int = 250) -> bool:
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True
    if len(stripped) < 400 and WIKI_BOT_STUB_RE.search(stripped):
        return True
    return False


def resolve_wikimedia_config(dataset_id: str, fallback: str) -> str:
    from datasets import get_dataset_config_names

    try:
        configs = get_dataset_config_names(dataset_id)
        ur_configs = sorted(c for c in configs if c.endswith(".ur") or c == "ur")
        if ur_configs:
            return ur_configs[-1]
    except Exception:
        pass
    return fallback


def resolve_wikimedia_ur_stream(
    candidates: tuple[str, ...],
) -> tuple[str, str] | None:
    from datasets import get_dataset_config_names

    for dataset_id in candidates:
        try:
            configs = get_dataset_config_names(dataset_id)
        except Exception:
            continue
        ur_configs = sorted(c for c in configs if c.endswith(".ur") or c == "ur")
        if ur_configs:
            return dataset_id, ur_configs[-1]
    return None


def extract_text_and_title(item: dict[str, Any]) -> tuple[str, str]:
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


def load_text_directory(
    input_dir: Path,
    target_chars: int = 1800,
    min_chunk_chars: int = 200,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for txt_path in sorted(input_dir.glob("*.txt")):
        raw = txt_path.read_text(encoding="utf-8")
        title = txt_path.stem.replace("-", " ").strip()
        chunks = chunk_classical_text(
            raw,
            title=title,
            target_chars=target_chars,
            min_chunk_chars=min_chunk_chars,
        )
        for chunk in chunks:
            records.append({"text": chunk, "source": txt_path.stem})
    return records


def load_hub_dedup_hashes(repo_id: str) -> set[str]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))

    seen: set[str] = set()
    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path in parquet_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                token=token,
                local_dir=tmpdir,
            )
            table = pq.read_table(local_path, columns=["dedup_hash"])
            for value in table["dedup_hash"].to_pylist():
                if isinstance(value, str) and value:
                    seen.add(value)

    print(
        f"Loaded {len(seen):,} existing dedup hashes from {len(parquet_files)} shards in {repo_id}."
    )
    return seen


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
    initial_seen_hashes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], AuditSummary]:
    effective_min_chars = min_chars if min_chars is not None else (250 if is_wiki else 150)

    seen_hashes: set[str] = set(initial_seen_hashes) if initial_seen_hashes else set()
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

        raw_text, title = extract_text_and_title(item)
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
    import pyarrow as pa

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
    import pyarrow as pa
    import pyarrow.parquet as pq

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
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required when --push-to-hub is set."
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


def iter_hf_stream(
    dataset_id: str, config_name: str | None = None
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    if config_name:
        ds = load_dataset(dataset_id, config_name, split="train", streaming=True)
    else:
        ds = load_dataset(dataset_id, split="train", streaming=True)
    for row in ds:
        yield dict(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate Ganjina Tier 1 (Heritage) and Tier 2 (Knowledge) datasets."
    )
    parser.add_argument(
        "--source",
        choices=("urwiki", "wikibooks", "poetry", "json", "textdir"),
        required=True,
        help="Upstream source to curate.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        help="Path to input JSON file or text directory.",
    )
    parser.add_argument(
        "--tier",
        choices=("heritage", "knowledge"),
        default=None,
        help="Override target tier.",
    )
    parser.add_argument(
        "--license",
        default=None,
        help="Override default upstream license tag.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/curation"),
        help="Output directory for Parquet shards and audit JSON.",
    )
    parser.add_argument("--shard-size", type=int, default=25000)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--seed-dedup-from-hub", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()

    min_chars: int | None = None
    if args.source == "json":
        if not args.input_path:
            parser.error("--input-path is required when --source json")
        raw_items = json.loads(args.input_path.read_text(encoding="utf-8"))
        source_name = args.input_path.stem
        default_tier = args.tier or "heritage"
        default_register = "literary" if default_tier == "heritage" else "educational"
        default_domain = "culture" if default_tier == "heritage" else "general"
        default_era = "classical" if default_tier == "heritage" else "modern"
        default_license = args.license or "CC0-1.0"
        default_is_permissive = default_license in ("CC0-1.0", "PD", "CC-BY-4.0", "ODC-By-1.0")
        is_wiki = False
        tier_dir = "tier1_heritage" if default_tier == "heritage" else "tier2_knowledge"
    elif args.source == "textdir":
        if not args.input_path or not args.input_path.is_dir():
            parser.error("--input-path must be an existing directory when --source textdir")
        raw_items = load_text_directory(args.input_path)
        source_name = args.input_path.name
        default_tier = args.tier or "heritage"
        default_register = "literary" if default_tier == "heritage" else "educational"
        default_domain = "literature" if default_tier == "heritage" else "general"
        default_era = "classical" if default_tier == "heritage" else "modern"
        default_license = args.license or "CC0-1.0"
        default_is_permissive = default_license in ("CC0-1.0", "PD", "CC-BY-4.0", "ODC-By-1.0")
        is_wiki = False
        tier_dir = "tier1_heritage" if default_tier == "heritage" else "tier2_knowledge"
    elif args.source == "poetry":
        print("Streaming ReySajju742/Urdu-Poetry-Dataset...")
        raw_items = iter_hf_stream("ReySajju742/Urdu-Poetry-Dataset")
        source_name = "urdu_poetry"
        default_tier = args.tier or "heritage"
        default_register = "poetry"
        default_domain = "literature"
        default_era = "classical"
        default_license = args.license or "unknown-open-hf"
        default_is_permissive = False
        is_wiki = False
        min_chars = 80
        tier_dir = "tier1_heritage"
    elif args.source == "wikibooks":
        resolved = resolve_wikimedia_ur_stream(("wikimedia/wikibooks", "wikimedia/wikisource"))
        if resolved is None:
            print("No Urdu config found in wikimedia/wikibooks or wikimedia/wikisource; skipping.")
            raw_items = iter(())
            source_name = "urwikibooks"
        else:
            ds_id, config = resolved
            print(f"Streaming {ds_id} ({config})...")
            raw_items = iter_hf_stream(ds_id, config)
            source_name = "urwikibooks" if "wikibooks" in ds_id else "urwikisource"
        default_tier = args.tier or "knowledge"
        default_register = "educational"
        default_domain = "education"
        default_era = "modern"
        default_license = args.license or "CC-BY-SA-4.0"
        default_is_permissive = False
        is_wiki = True
        tier_dir = "tier2_knowledge"
    else:
        config = resolve_wikimedia_config("wikimedia/wikipedia", "20231101.ur")
        print(f"Streaming wikimedia/wikipedia ({config})...")
        raw_items = iter_hf_stream("wikimedia/wikipedia", config)
        source_name = "urwiki"
        default_tier = args.tier or "knowledge"
        default_register = "encyclopedic"
        default_domain = "general"
        default_era = "modern"
        default_license = args.license or "CC-BY-SA-4.0"
        default_is_permissive = False
        is_wiki = True
        tier_dir = "tier2_knowledge"

    initial_hashes: set[str] | None = None
    if args.seed_dedup_from_hub:
        initial_hashes = load_hub_dedup_hashes(args.repo_id)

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
        initial_seen_hashes=initial_hashes,
    )

    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / f"{source_name}-audit.json"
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
    main()
