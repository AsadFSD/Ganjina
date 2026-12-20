from __future__ import annotations

import argparse
import bz2
from collections import Counter
from dataclasses import asdict, dataclass, field
import html
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterable, Iterator
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from normalizer import (
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    chunk_classical_text,
    clean_poetry_text,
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
    lowered = {str(k).lower(): v for k, v in item.items()}
    for key in (
        "text",
        "content",
        "poem",
        "ghazal",
        "sher",
        "shair",
        "couplet",
        "verse",
        "poetry",
        "body",
    ):
        val = item.get(key) or lowered.get(key)
        if val:
            raw_text = str(val)
            break

    title = ""
    for key in ("title", "poet", "author", "poet_name"):
        val = item.get(key) or lowered.get(key)
        if val:
            title = str(val).strip()
            break

    return raw_text, title


WIKI_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
WIKI_REF_BLOCK_RE = re.compile(r"<ref\b[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
WIKI_REF_SELF_RE = re.compile(r"<ref\b[^>]*/\s*>", re.IGNORECASE)
WIKI_NOINCLUDE_RE = re.compile(r"<noinclude>.*?</noinclude>", re.DOTALL | re.IGNORECASE)
WIKI_PAGES_TAG_RE = re.compile(r"<pages?\b[^>]*/?\s*>", re.IGNORECASE)
WIKI_HTML_TAG_RE = re.compile(r"<[^>]+>")
WIKI_FILE_LINK_RE = re.compile(
    r"\[\[(?:Category|File|Image|زمرہ|فائل|تصویر):[^\]]+\]\]",
    re.IGNORECASE,
)
WIKI_SIMPLE_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
WIKI_PIPED_LINK_RE = re.compile(r"\[\[[^|\]]+\|([^\]]+)\]\]")
WIKI_PLAIN_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
WIKI_HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)
WIKI_REDIRECT_RE = re.compile(r"^\s*#(?:redirect|رجوع_مکرر)\b", re.IGNORECASE)
USER_AGENT = "GanjinaUrdu/3.0 (+https://github.com/AsadFSD/Ganjina)"
PERMISSIVE_HF_LICENSES = frozenset(
    {
        "cc0-1.0",
        "pd",
        "public-domain",
        "mit",
        "apache-2.0",
        "odc-by",
        "odc-by-1.0",
        "cc-by-4.0",
        "cc-by-3.0",
    }
)


def strip_wikitext(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = WIKI_COMMENT_RE.sub("", text)
    text = WIKI_REF_BLOCK_RE.sub("", text)
    text = WIKI_REF_SELF_RE.sub("", text)
    text = WIKI_NOINCLUDE_RE.sub("", text)
    text = WIKI_PAGES_TAG_RE.sub("", text)
    text = WIKI_FILE_LINK_RE.sub("", text)
    for _ in range(6):
        updated = WIKI_SIMPLE_TEMPLATE_RE.sub("", text)
        if updated == text:
            break
        text = updated
    text = WIKI_PIPED_LINK_RE.sub(r"\1", text)
    text = WIKI_PLAIN_LINK_RE.sub(r"\1", text)
    text = WIKI_HTML_TAG_RE.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    text = WIKI_HEADING_RE.sub(r"\1", text)
    return clean_wiki_text(text)


def iter_wikimedia_xml_bz2(stream: Any) -> Iterator[dict[str, Any]]:
    for _, elem in ET.iterparse(stream, events=("end",)):
        if elem.tag.rsplit("}", 1)[-1] != "page":
            continue
        ns = ""
        title = ""
        raw_text = ""
        for child in elem:
            local = child.tag.rsplit("}", 1)[-1]
            if local == "ns" and child.text:
                ns = child.text.strip()
            elif local == "title" and child.text:
                title = child.text.strip()
            elif local == "revision":
                for rev_child in child:
                    if rev_child.tag.rsplit("}", 1)[-1] == "text" and rev_child.text:
                        raw_text = rev_child.text
                        break
        elem.clear()
        if ns != "0" or not raw_text or WIKI_REDIRECT_RE.match(raw_text):
            continue
        cleaned = strip_wikitext(raw_text)
        if cleaned:
            yield {"title": title, "text": cleaned}


def stream_wikimedia_dump(project: str, chunk_long: bool = False) -> Iterator[dict[str, Any]]:
    url = f"https://dumps.wikimedia.org/{project}/latest/{project}-latest-pages-articles.xml.bz2"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with tempfile.TemporaryDirectory() as tmpdir:
        dump_path = Path(tmpdir) / f"{project}.xml.bz2"
        print(f"Downloading {url}...")
        with urllib.request.urlopen(req, timeout=120) as resp, dump_path.open("wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        with bz2.open(dump_path, "rb") as stream:
            for item in iter_wikimedia_xml_bz2(stream):
                text = item["text"]
                title = item["title"]
                if chunk_long and len(text) > 2200:
                    for chunk in chunk_classical_text(text, title=title, target_chars=1800, min_chunk_chars=200):
                        yield {"text": chunk}
                else:
                    yield item


def stream_archive_urdu_books(
    max_books: int = 50,
    max_file_bytes: int = 15_000_000,
) -> Iterator[dict[str, Any]]:
    query = urllib.parse.quote("language:Urdu AND mediatype:texts AND year:[1800 TO 1950]")
    search_url = (
        f"https://archive.org/advancedsearch.php?q={query}"
        f"&fl[]=identifier&fl[]=title&fl[]=year&rows={max_books}&output=json"
    )
    req = urllib.request.Request(search_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    docs = payload.get("response", {}).get("docs", [])
    for doc in docs:
        identifier = str(doc.get("identifier", "")).strip()
        title = str(doc.get("title", "")).strip()
        if not identifier:
            continue
        meta_url = f"https://archive.org/metadata/{urllib.parse.quote(identifier)}"
        try:
            meta_req = urllib.request.Request(meta_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(meta_req, timeout=60) as mresp:
                meta = json.loads(mresp.read().decode("utf-8"))
        except Exception:
            continue
        files = meta.get("files", [])
        target_name = ""
        for fobj in files:
            name = str(fobj.get("name", ""))
            size = int(fobj.get("size", 0) or 0)
            if (name.endswith("_djvu.txt") or name.endswith(".txt")) and 1000 <= size <= max_file_bytes:
                target_name = name
                if name.endswith("_djvu.txt"):
                    break
        if not target_name:
            continue
        dl_url = f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(target_name)}"
        try:
            dl_req = urllib.request.Request(dl_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(dl_req, timeout=120) as dresp:
                raw_text = dresp.read().decode("utf-8", errors="ignore")
        except Exception:
            continue
        for chunk in chunk_classical_text(raw_text, title=title, target_chars=1800, min_chunk_chars=250):
            yield {
                "text": chunk,
                "source": f"archive-{identifier}",
                "era": "classical",
                "license": "PD",
                "is_permissive": True,
            }


def resolve_hf_dataset_license(
    dataset_id: str, fallback: str = "unknown-open-hf"
) -> tuple[str, bool]:
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=os.environ.get("HF_TOKEN")).dataset_info(dataset_id)
        card_data = getattr(info, "card_data", None)
        raw_lic = getattr(card_data, "license", None) if card_data else None
        if isinstance(raw_lic, list) and raw_lic:
            lic = str(raw_lic[0]).strip()
        elif raw_lic:
            lic = str(raw_lic).strip()
        else:
            lic = fallback
    except Exception:
        lic = fallback
    return lic, lic.lower() in PERMISSIVE_HF_LICENSES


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
    parquet_files = sorted(
        f
        for f in files
        if f.startswith("data/") and not f.startswith("data/gold/") and f.endswith(".parquet")
    )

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
    is_poetry: bool = False,
    min_chars: int | None = None,
    min_script_purity: float | None = None,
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
        if is_poetry:
            raw_text = clean_poetry_text(raw_text)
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
        if min_script_purity is not None and result.script_purity < min_script_purity:
            reasons.append("strict_purity_threshold")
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
        choices=(
            "urwiki",
            "wikisource",
            "wikibooks",
            "poetry",
            "ghazals",
            "shers",
            "archive",
            "json",
            "textdir",
        ),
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
    parser.add_argument("--max-books", type=int, default=50)
    parser.add_argument("--seed-dedup-from-hub", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()

    min_chars: int | None = None
    min_script_purity: float | None = None
    is_poetry = False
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
        is_poetry = True
        min_chars = 80
        tier_dir = "tier1_heritage"
    elif args.source == "ghazals":
        print("Streaming keplersystems/UrduGhazals-25k...")
        raw_items = iter_hf_stream("keplersystems/UrduGhazals-25k")
        resolved_lic, resolved_perm = resolve_hf_dataset_license("keplersystems/UrduGhazals-25k")
        source_name = "urdu-ghazals"
        default_tier = args.tier or "heritage"
        default_register = "poetry"
        default_domain = "literature"
        default_era = "classical"
        default_license = args.license or resolved_lic
        default_is_permissive = (
            default_license.lower() in PERMISSIVE_HF_LICENSES if args.license else resolved_perm
        )
        is_wiki = False
        is_poetry = True
        min_chars = 60
        tier_dir = "tier1_heritage"
    elif args.source == "shers":
        print("Streaming keplersystems/UrduShers-10k...")
        raw_items = iter_hf_stream("keplersystems/UrduShers-10k")
        resolved_lic, resolved_perm = resolve_hf_dataset_license("keplersystems/UrduShers-10k")
        source_name = "urdu-shers"
        default_tier = args.tier or "heritage"
        default_register = "poetry"
        default_domain = "literature"
        default_era = "classical"
        default_license = args.license or resolved_lic
        default_is_permissive = (
            default_license.lower() in PERMISSIVE_HF_LICENSES if args.license else resolved_perm
        )
        is_wiki = False
        is_poetry = True
        min_chars = 35
        tier_dir = "tier1_heritage"
    elif args.source == "wikisource":
        raw_items = stream_wikimedia_dump("urwikisource", chunk_long=True)
        source_name = "urwikisource"
        default_tier = args.tier or "heritage"
        default_register = "literary"
        default_domain = "literature"
        default_era = "classical"
        default_license = args.license or "CC-BY-SA-4.0"
        default_is_permissive = False
        is_wiki = True
        min_chars = 150
        tier_dir = "tier1_heritage"
    elif args.source == "archive":
        print(f"Fetching up to {args.max_books} pre-1950 public-domain Urdu books from archive.org...")
        raw_items = stream_archive_urdu_books(max_books=args.max_books)
        source_name = "archive-pd-books"
        default_tier = args.tier or "heritage"
        default_register = "literary"
        default_domain = "literature"
        default_era = "classical"
        default_license = args.license or "PD"
        default_is_permissive = True
        is_wiki = False
        min_chars = 250
        min_script_purity = 0.90
        tier_dir = "tier1_heritage"
    elif args.source == "wikibooks":
        raw_items = stream_wikimedia_dump("urwikibooks", chunk_long=False)
        source_name = "urwikibooks"
        default_tier = args.tier or "knowledge"
        default_register = "educational"
        default_domain = "education"
        default_era = "modern"
        default_license = args.license or "CC-BY-SA-4.0"
        default_is_permissive = False
        is_wiki = True
        min_chars = 200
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
        is_poetry=is_poetry,
        min_chars=min_chars,
        min_script_purity=min_script_purity,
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
