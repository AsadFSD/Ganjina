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
import urllib.request

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID, get_pyarrow_schema, load_hub_dedup_hashes
from normalizer import (
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    strip_diacritics,
)
from qualityv3 import (
    BenchmarkDecontaminator,
    MinHashLSHIndex,
    clean_paragraphs_v3,
    classify_urdu_domain,
    score_urdu_edu,
)

SOURCE_METADATA: dict[str, tuple[str, bool]] = {
    "fineweb2": ("ODC-By-1.0", True),
    "fineweb2-urd": ("ODC-By-1.0", True),
    "madlad400": ("ODC-By-1.0", True),
    "hplt3": ("CC0-1.0", True),
    "sangraha": ("CC0-1.0", True),
    "culturax": ("CulturaX-Research", False),
}

SHARD_PREFIXES: dict[str, str] = {
    "fineweb2": "fineweb2_urd",
    "fineweb2-urd": "fineweb2_urd",
    "madlad400": "madlad400_ur",
    "hplt3": "hplt3_urd",
    "sangraha": "sangraha_ur",
    "culturax": "culturax_ur",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"[۔؟!]")

POSITIVE_URDU_ANCHORS = [
    "passage: اردو ادب اور لسانیات کی تاریخ میں نثر نگاری نے سادگی، روانی اور فکری گہرائی اختیار کی جس سے علمی اور سائنسی موضوعات کی تفہیم ممکن ہوئی۔",
    "passage: سائنسی طریقہ کار میں مشاہدہ، تجربہ اور تجزیہ بنیادی حیثیت رکھتے ہیں تاکہ فطری قوانین کو درست انداز میں سمجھا جا سکے۔",
    "passage: پاکستان اور جنوبی ایشیا کی تاریخ میں تعلیمی اداروں، کتب خانوں اور تحقیقی مراکز نے علم و دانش کے فروغ میں کلیدی کردار ادا کیا۔",
    "passage: معیشت، زراعت اور جدید ٹیکنالوجی کے باہمی ربط کو سمجھنے کے لیے مستند اعداد و شمار اور منطقی استدلال نہایت ضروری ہے۔",
    "passage: شاعری میں استعارہ، تشبیہ اور علامت انسانی احساسات و مشاہدات کو ایک منفرد جمالیاتی پیرائے میں بیان کرتے ہیں۔",
    "passage: ماحولیاتی تحفظ اور صاف توانائی کے منصوبے آنے والی نسلوں کے لیے پائیدار مستقبل کی ضمانت فراہم کرتے ہیں۔",
]

NEGATIVE_URDU_ANCHORS = [
    "passage: یہاں کلک کریں ابھی خریدیں مفت آفر محدود وقت کے لیے ڈسکاؤنٹ کوڈ شیئر کریں سبسکرائب کریں۔",
    "passage: بریکنگ نیوز وائرل ویڈیو دیکھ کر آپ حیران رہ جائیں گے مزید جاننے کے لیے نیچے لنک پر کلک کریں۔",
    "passage: لاگ ان سائن اپ پاس ورڈ بھول گئے ہوم پیج پرائیویسی پالیسی شرائط و ضوابط تمام حقوق محفوظ ہیں۔",
    "passage: آن لائن پیسے کمائیں گھر بیٹھے روزانہ ہزاروں روپے کمانے کا آسان طریقہ ابھی رجسٹر کریں۔",
    "passage: قیمت رابطہ نمبر ایڈریس فون واٹس ایپ آرڈر بک کروائیں ہوم ڈیلیوری دستیاب ہے۔",
    "passage: ٹیگز زمرہ جات متعلقہ پوسٹس اگلا صفحہ پچھلا صفحہ تبصرہ شائع کریں۔",
]


@dataclass
class Tier3AuditSummary:
    source: str
    scorer: str = "heuristic"
    tier: str = "web_refined"
    seeded_dedup_hashes: int = 0
    skipped_docs: int = 0
    total_seen: int = 0
    total_passed: int = 0
    exact_duplicates_dropped: int = 0
    near_duplicates_dropped: int = 0
    low_quality_dropped: int = 0
    total_rejected: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    quality_distribution: dict[str, int] = field(default_factory=dict)
    shards_written: int = 0
    next_start_shard: int = 0
    total_chars: int = 0
    total_words: int = 0
    mean_script_purity: float = 0.0
    pass_rate: float = 0.0


def score_urdu_quality(
    text: str,
    script_purity: float,
    urdu_marker_hits: int,
) -> int:
    if not text or script_purity < 0.80:
        return 0

    urls = URL_RE.findall(text)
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

    sentence_marks = len(SENTENCE_END_RE.findall(text))
    paragraphs = len([p for p in text.split("\n\n") if len(p.strip()) >= 60])
    substantial_lines = len([l for l in non_empty_lines if len(l) >= 60])
    has_multi_block_structure = paragraphs >= 2 or substantial_lines >= 3

    if (
        word_count >= 200
        and script_purity >= 0.96
        and ttr >= 0.45
        and urdu_marker_hits >= 12
        and sentence_marks >= 4
        and has_multi_block_structure
        and len(urls) == 0
        and digit_ratio <= 0.05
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

    if word_count >= 60 and script_purity >= 0.90 and urdu_marker_hits >= 3:
        return 3

    return 2


class UrduGPUQualityScorer:
    def __init__(self, model_id: str = "intfloat/multilingual-e5-small") -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.F = F
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.pos_emb = self.encode(POSITIVE_URDU_ANCHORS).mean(dim=0, keepdim=True)
        self.pos_emb = F.normalize(self.pos_emb, p=2, dim=-1)
        self.neg_emb = self.encode(NEGATIVE_URDU_ANCHORS).mean(dim=0, keepdim=True)
        self.neg_emb = F.normalize(self.neg_emb, p=2, dim=-1)
        print(f"Loaded GPU quality scorer ({model_id}) on {self.device}.")

    def encode(self, texts: list[str]):
        with self.torch.no_grad():
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            summed = self.torch.sum(outputs.last_hidden_state * mask, 1)
            counts = self.torch.clamp(mask.sum(1), min=1e-9)
            emb = summed / counts
            return self.F.normalize(emb, p=2, dim=-1)

    def score_batch(self, texts: list[str], heuristic_scores: list[int]) -> list[int]:
        if not texts:
            return []
        queries = [f"passage: {t[:1200]}" for t in texts]
        emb = self.encode(queries)
        pos_sim = self.torch.matmul(emb, self.pos_emb.T).squeeze(-1)
        neg_sim = self.torch.matmul(emb, self.neg_emb.T).squeeze(-1)
        margins = (pos_sim - neg_sim).detach().cpu().tolist()

        final_scores: list[int] = []
        for base_score, margin in zip(heuristic_scores, margins):
            if margin <= -0.06:
                score = 0
            elif margin <= -0.02:
                score = max(1, base_score - 1)
            elif margin >= 0.05:
                score = min(5, base_score + 1)
            else:
                score = base_score
            final_scores.append(int(score))
        return final_scores


def compute_prefix_hash(text: str, prefix_len: int = 200) -> str:
    cleaned = re.sub(r"\s+", " ", strip_diacritics(text)).strip()[:prefix_len]
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]


def write_and_maybe_upload_shard(
    batch: list[dict[str, Any]],
    output_dir: Path,
    shard_idx: int,
    shard_prefix: str,
    push_to_hub: bool,
    repo_id: str,
    cleanup_shards: bool,
    hub_subfolder: str = "data/tier3_web_refined",
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / f"{shard_prefix}-{shard_idx:05d}.parquet"
    table = pa.Table.from_pylist(batch, schema=get_pyarrow_schema())
    pq.write_table(table, shard_path, compression="zstd")

    if push_to_hub:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HF_TOKEN environment variable is required when --push-to-hub is set."
            )
        path_in_repo = f"{hub_subfolder}/{shard_path.name}"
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


def iter_upstream_stream(source: str) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    if source == "madlad400":
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        clean_paths: list[str] = []
        for folder in ("data-v1p5/ur", "data/ur"):
            try:
                entries = api.list_repo_tree(
                    "allenai/MADLAD-400",
                    path_in_repo=folder,
                    repo_type="dataset",
                )
            except Exception:
                continue
            found = sorted(
                getattr(entry, "path", "")
                for entry in entries
                if "clean" in getattr(entry, "path", "")
                and getattr(entry, "path", "").endswith(".jsonl.gz")
            )
            if found:
                clean_paths = found
                break

        if not clean_paths:
            raise RuntimeError("Could not find clean Urdu JSONL files in allenai/MADLAD-400.")

        data_files = [f"hf://datasets/allenai/MADLAD-400/{p}" for p in clean_paths]
        ds = load_dataset("json", data_files=data_files, split="train", streaming=True)
    elif source == "hplt3":
        map_urls = (
            "https://data.hplt-project.org/three/sorted/urd_Arab.map",
            "https://data.hplt-project.org/three/deduplicated/urd_Arab.map",
            "https://data.hplt-project.org/three/cleaned/urd_Arab.map",
        )
        source_urls: list[str] = []
        for map_url in map_urls:
            try:
                req = urllib.request.Request(
                    map_url,
                    headers={"User-Agent": "GanjinaUrdu/3.0"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    lines = [
                        line.strip()
                        for line in resp.read().decode("utf-8", errors="ignore").splitlines()
                        if line.strip().startswith("http")
                    ]
                if lines:
                    source_urls = lines
                    break
            except Exception:
                continue
        if not source_urls:
            raise RuntimeError("Could not load HPLT 3.0 urd_Arab shard map.")
        for shard_url in source_urls:
            try:
                ds_part = load_dataset(
                    "json",
                    data_files=shard_url,
                    split="train",
                    streaming=True,
                )
                for row in ds_part:
                    item = dict(row)
                    if not item.get("text"):
                        item["text"] = item.get("f", "")
                    if not item.get("url"):
                        item["url"] = item.get("u", "")
                    yield item
            except Exception:
                continue
        return
    elif source == "sangraha":
        for cfg in ("verified", "unverified"):
            try:
                ds_part = load_dataset("ai4bharat/sangraha", data_dir=f"{cfg}/urd", split="train", streaming=True)
                for row in ds_part:
                    yield dict(row)
            except Exception:
                continue
        return
    elif source == "culturax":
        ds = load_dataset(
            "uonlp/CulturaX",
            "ur",
            split="train",
            streaming=True,
            token=os.environ.get("HF_TOKEN"),
        )
    else:
        ds = load_dataset("HuggingFaceFW/fineweb-2", "urd_Arab", split="train", streaming=True)
    for row in ds:
        yield dict(row)


def curate_tier3_stream(
    raw_items: Iterable[dict[str, Any]],
    output_dir: Path,
    source_name: str = "fineweb2",
    min_chars: int = 200,
    min_quality: int = 2,
    max_docs: int | None = 100000,
    skip_docs: int = 0,
    start_shard: int = 0,
    shard_size: int = 25000,
    scorer_mode: str = "heuristic",
    gpu_batch_size: int = 64,
    dry_run: bool = False,
    push_to_hub: bool = False,
    repo_id: str = DEFAULT_REPO_ID,
    cleanup_shards: bool = False,
    initial_seen_hashes: set[str] | None = None,
    gold_only: bool = False,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
    decontaminate: bool = False,
    eval_hashes_path: Path | None = None,
) -> tuple[list[dict[str, Any]], Tier3AuditSummary]:
    gpu_scorer = UrduGPUQualityScorer() if scorer_mode == "gpu" else None
    default_license, default_permissive = SOURCE_METADATA.get(
        source_name, ("ODC-By-1.0", True)
    )
    shard_prefix = SHARD_PREFIXES.get(source_name, source_name)
    effective_min_quality = max(min_quality, 4) if gold_only else min_quality
    hub_subfolder = "data/gold" if gold_only else "data/tier3_web_refined"

    ckpt_path = checkpoint_dir / f"{source_name}-checkpoint.json" if checkpoint_dir else None
    lsh_path = checkpoint_dir / f"{source_name}-minhash.json" if checkpoint_dir else None
    lsh_index = (
        MinHashLSHIndex.load_checkpoint(lsh_path)
        if (resume and lsh_path is not None and lsh_path.exists())
        else MinHashLSHIndex()
    )

    decontam: BenchmarkDecontaminator | None = None
    if decontaminate:
        decontam = (
            BenchmarkDecontaminator.load_hashes(eval_hashes_path)
            if (eval_hashes_path is not None and eval_hashes_path.exists())
            else BenchmarkDecontaminator()
        )
        decontam.load_eval_and_benchmarks(include_hf_benchmarks=True)

    seen_exact: set[str] = set(initial_seen_hashes) if initial_seen_hashes else set()
    seen_prefix: set[str] = set()
    rejection_counter: Counter[str] = Counter()
    quality_counter: Counter[str] = Counter()

    buffer: list[dict[str, Any]] = []
    dry_run_records: list[dict[str, Any]] = []
    pending_candidates: list[tuple[Any, dict[str, Any], int]] = []

    skipped = 0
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
    raw_idx = 0

    if resume and ckpt_path is not None and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        skip_docs = max(skip_docs, int(ckpt.get("last_raw_index", 0)))
        start_shard = max(start_shard, int(ckpt.get("next_start_shard", start_shard)))

    def save_progress() -> None:
        if ckpt_path is not None and not dry_run:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_text(
                json.dumps(
                    {
                        "source": source_name,
                        "last_raw_index": raw_idx,
                        "next_start_shard": start_shard + shards_written,
                        "total_seen": total_seen,
                        "total_passed": total_passed,
                        "shards_written": shards_written,
                        "exact_dups": exact_dups,
                        "near_dups": near_dups,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if lsh_path is not None:
                lsh_index.save_checkpoint(lsh_path)

    def flush_shard_if_ready(force: bool = False) -> None:
        nonlocal shards_written
        while len(buffer) >= shard_size or (force and buffer):
            take = buffer[:shard_size]
            del buffer[:shard_size]
            write_and_maybe_upload_shard(
                batch=take,
                output_dir=output_dir,
                shard_idx=start_shard + shards_written,
                shard_prefix=shard_prefix,
                push_to_hub=push_to_hub,
                repo_id=repo_id,
                cleanup_shards=cleanup_shards,
                hub_subfolder=hub_subfolder,
            )
            shards_written += 1
            save_progress()

    def finalize_candidates() -> None:
        nonlocal total_passed, low_quality, purity_sum, total_chars, total_words
        if not pending_candidates:
            return

        if gpu_scorer is not None:
            scores = gpu_scorer.score_batch(
                [cand[0].normalized_text for cand in pending_candidates],
                [cand[2] for cand in pending_candidates],
            )
        else:
            scores = [cand[2] for cand in pending_candidates]

        for (result, item, _), q_score in zip(pending_candidates, scores):
            if max_docs is not None and total_passed >= max_docs:
                break
            if q_score < effective_min_quality or (gold_only and result.script_purity < 0.95):
                low_quality += 1
                continue

            inferred_domain = str(item.get("domain") or classify_urdu_domain(result.normalized_text))
            record = build_ganjina_record(
                result=result,
                tier="web_refined",
                register="web_prose",
                domain=inferred_domain,
                era="modern",
                source=str(item.get("source", shard_prefix)),
                license_name=str(item.get("license", default_license)),
                is_permissive=bool(item.get("is_permissive", default_permissive)),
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
                    flush_shard_if_ready()

        pending_candidates.clear()

    for item in raw_items:
        raw_idx += 1
        if skipped < skip_docs:
            skipped += 1
            continue
        if max_docs is not None and total_passed >= max_docs:
            break
        total_seen += 1

        raw_text = str(item.get("text", "") or "")
        cleaned_para_text, _ = clean_paragraphs_v3(raw_text)
        result = analyze_document(cleaned_para_text, tier="web_refined", min_chars=min_chars)
        if not result.passed:
            total_rejected += 1
            for reason in result.rejection_reasons:
                rejection_counter[reason.split("(", 1)[0]] += 1
            continue

        if decontam is not None and decontam.is_contaminated(result.normalized_text):
            total_rejected += 1
            rejection_counter["benchmark_contaminated"] += 1
            continue

        if result.dedup_hash in seen_exact:
            exact_dups += 1
            continue
        prefix_hash = compute_prefix_hash(result.normalized_text)
        if prefix_hash in seen_prefix or lsh_index.check_and_add(result.normalized_text):
            near_dups += 1
            continue

        seen_exact.add(result.dedup_hash)
        seen_prefix.add(prefix_hash)

        h_score = score_urdu_edu(
            result.normalized_text,
            result.script_purity,
            result.urdu_marker_hits,
        )
        pending_candidates.append((result, item, h_score))

        batch_limit = gpu_batch_size if gpu_scorer is not None else 1
        if len(pending_candidates) >= batch_limit:
            finalize_candidates()

    finalize_candidates()
    if not dry_run and buffer:
        flush_shard_if_ready(force=True)

    summary = Tier3AuditSummary(
        source=shard_prefix,
        scorer=scorer_mode,
        seeded_dedup_hashes=len(initial_seen_hashes) if initial_seen_hashes else 0,
        skipped_docs=skipped,
        total_seen=total_seen,
        total_passed=total_passed,
        exact_duplicates_dropped=exact_dups,
        near_duplicates_dropped=near_dups,
        low_quality_dropped=low_quality,
        total_rejected=total_rejected,
        rejection_counts=dict(rejection_counter),
        quality_distribution=dict(sorted(quality_counter.items())),
        shards_written=shards_written,
        next_start_shard=start_shard + shards_written,
        total_chars=total_chars,
        total_words=total_words,
        mean_script_purity=round(purity_sum / total_passed, 4) if total_passed else 0.0,
        pass_rate=round(total_passed / total_seen, 4) if total_seen else 0.0,
    )
    return dry_run_records, summary


def detect_next_hub_shard(repo_id: str, hub_subfolder: str, shard_prefix: str) -> int:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    pat = re.compile(rf"^{re.escape(hub_subfolder)}/{re.escape(shard_prefix)}-(\d+)\.parquet$")
    max_idx = -1
    for f in files:
        m = pat.match(f)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate Ganjina Tier 3 (Refined Open Web) with heuristic or GPU scoring."
    )
    parser.add_argument(
        "--source",
        choices=("fineweb2", "madlad400", "hplt3", "sangraha", "culturax"),
        default="fineweb2",
        help="Upstream Tier 3 Urdu web corpus.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/tier3"),
        help="Output directory for Parquet shards and audit JSON.",
    )
    parser.add_argument("--shard-size", type=int, default=25000)
    parser.add_argument(
        "--max-docs",
        type=int,
        default=100000,
        help="Maximum documents to pass (0 or negative for unlimited).",
    )
    parser.add_argument("--skip-docs", type=int, default=0)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--min-quality", type=int, default=2)
    parser.add_argument("--gold-only", action="store_true")
    parser.add_argument(
        "--scorer",
        choices=("heuristic", "gpu"),
        default="heuristic",
    )
    parser.add_argument("--seed-dedup-from-hub", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--decontaminate", action="store_true")
    parser.add_argument("--eval-hashes", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--cleanup-shards", action="store_true")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()

    initial_hashes: set[str] | None = None
    start_shard = args.start_shard
    if args.seed_dedup_from_hub:
        initial_hashes = load_hub_dedup_hashes(args.repo_id)
        if start_shard == 0:
            hub_sub = "data/gold" if args.gold_only else "data/tier3_web_refined"
            shard_prefix = SHARD_PREFIXES.get(args.source, args.source)
            start_shard = detect_next_hub_shard(args.repo_id, hub_sub, shard_prefix)
            print(f"Auto-detected next free Hub shard for {shard_prefix}: {start_shard}")

    max_docs = None if args.max_docs <= 0 else args.max_docs
    print(f"Streaming {args.source} (skip={args.skip_docs}, start_shard={start_shard}, scorer={args.scorer}, gold={args.gold_only})...")
    _, summary = curate_tier3_stream(
        raw_items=iter_upstream_stream(args.source),
        output_dir=args.output_dir,
        source_name=args.source,
        min_quality=args.min_quality,
        max_docs=max_docs,
        skip_docs=args.skip_docs,
        start_shard=start_shard,
        shard_size=args.shard_size,
        scorer_mode=args.scorer,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
        repo_id=args.repo_id,
        cleanup_shards=args.cleanup_shards,
        initial_seen_hashes=initial_hashes,
        gold_only=args.gold_only,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        decontaminate=args.decontaminate,
        eval_hashes_path=args.eval_hashes,
    )

    summary_json = json.dumps(asdict(summary), ensure_ascii=False, indent=2)
    print(summary_json)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"{args.source}-audit.json").write_text(
            summary_json, encoding="utf-8"
        )


if __name__ == "__main__":
    main()
