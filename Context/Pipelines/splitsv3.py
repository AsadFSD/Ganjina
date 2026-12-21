from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID, get_pyarrow_schema
from normalizer import STANDARD_VERSION, analyze_document, build_ganjina_record, normalize_urdu_text, strip_diacritics
from qualityv3 import (
    BenchmarkDecontaminator,
    MinHashLSHIndex,
    clean_paragraphs_v3,
    classify_urdu_domain,
    compute_repeat_ratios,
)


def _upload_parquet(
    rows: list[dict[str, Any]],
    schema: Any,
    local_path: Path,
    repo_id: str,
    path_in_repo: str,
    push_to_hub: bool,
    commit_message: str,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    local_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, local_path, compression="zstd")

    if push_to_hub:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required when --push-to-hub is set.")
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_message,
        )
        print(f"Uploaded -> {repo_id}:{path_in_repo} ({len(rows)} rows)")


def build_eval_split(
    repo_id: str,
    output_dir: Path,
    checkpoint_dir: Path,
    max_rows: int = 5000,
    push_to_hub: bool = False,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    tier_files = {
        "heritage": sorted(f for f in files if f.startswith("data/tier1_heritage/") and f.endswith(".parquet")),
        "knowledge": sorted(f for f in files if f.startswith("data/tier2_knowledge/") and f.endswith(".parquet")),
        "web_refined": sorted(f for f in files if f.startswith("data/tier3_web_refined/") and f.endswith(".parquet")),
    }

    decontam = BenchmarkDecontaminator()
    decontam.load_eval_and_benchmarks(include_hf_benchmarks=True)

    quotas = {
        "heritage": min(1000, max_rows // 5),
        "knowledge": min(1500, (max_rows * 3) // 10),
        "web_refined": max_rows - min(1000, max_rows // 5) - min(1500, (max_rows * 3) // 10),
    }

    rng = random.Random(2026)
    selected_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    with tempfile.TemporaryDirectory() as tmpdir:
        for tier_name, rel_paths in tier_files.items():
            quota = quotas[tier_name]
            collected = 0
            for rel_path in rel_paths:
                if collected >= quota:
                    break
                local_file = hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_path,
                    repo_type="dataset",
                    token=token,
                    local_dir=tmpdir,
                )
                rows = pq.read_table(local_file).to_pylist()
                rng.shuffle(rows)
                for row in rows:
                    if collected >= quota:
                        break
                    purity = float(row.get("script_purity", 0.0))
                    q_score = int(row.get("quality_score", 0))
                    text = str(row.get("text", "") or "")
                    dhash = str(row.get("dedup_hash", ""))
                    if purity < 0.96 or len(text) < 250 or dhash in seen_hashes:
                        continue
                    if tier_name == "web_refined" and q_score < 4:
                        continue
                    if decontam.is_contaminated(text):
                        continue
                    seen_hashes.add(dhash)
                    row["tier"] = "eval"
                    selected_rows.append(row)
                    collected += 1

    eval_hashes_path = checkpoint_dir / "eval-13grams.json"
    eval_decontam = BenchmarkDecontaminator()
    eval_decontam.load_eval_and_benchmarks(
        eval_texts=[r["text"] for r in selected_rows],
        include_hf_benchmarks=True,
    )
    eval_decontam.save_hashes(eval_hashes_path)

    eval_path = output_dir / "eval-00000.parquet"
    _upload_parquet(
        rows=selected_rows,
        schema=get_pyarrow_schema(),
        local_path=eval_path,
        repo_id=repo_id,
        path_in_repo="data/eval/eval-00000.parquet",
        push_to_hub=push_to_hub,
        commit_message=f"Add decontaminated eval split ({len(selected_rows)} rows, v{STANDARD_VERSION})",
    )
    return {
        "mode": "eval",
        "rows_written": len(selected_rows),
        "eval_hashes_path": str(eval_hashes_path),
    }


def _instruct_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("prompt", pa.string()),
            ("response", pa.string()),
            ("tier", pa.string()),
            ("domain", pa.string()),
            ("source", pa.string()),
            ("license", pa.string()),
            ("is_permissive", pa.bool_()),
            ("script_purity", pa.float32()),
            ("dedup_hash", pa.string()),
            ("standard_version", pa.string()),
        ]
    )


def _parallel_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("en", pa.string()),
            ("ur", pa.string()),
            ("tier", pa.string()),
            ("source", pa.string()),
            ("license", pa.string()),
            ("is_permissive", pa.bool_()),
            ("ur_script_purity", pa.float32()),
            ("dedup_hash", pa.string()),
            ("standard_version", pa.string()),
        ]
    )


def _load_checkpoint(ckpt_path: Path, resume: bool) -> dict[str, Any]:
    if resume and ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    return {"seen_rows": 0, "written_rows": 0, "shards_written": 0}


def _save_checkpoint(ckpt_path: Path, data: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_instruct_split(
    repo_id: str,
    output_dir: Path,
    checkpoint_dir: Path,
    shard_size: int = 25000,
    max_rows: int = 150000,
    resume: bool = False,
    push_to_hub: bool = False,
) -> dict[str, Any]:
    from datasets import load_dataset

    eval_hashes_path = checkpoint_dir / "eval-13grams.json"
    decontam = (
        BenchmarkDecontaminator.load_hashes(eval_hashes_path)
        if eval_hashes_path.exists()
        else BenchmarkDecontaminator()
    )
    decontam.load_eval_and_benchmarks(include_hf_benchmarks=True)

    ckpt_path = checkpoint_dir / "instruct-checkpoint.json"
    ckpt = _load_checkpoint(ckpt_path, resume)
    skip_rows = int(ckpt["seen_rows"])
    written = int(ckpt["written_rows"])
    shard_idx = int(ckpt["shards_written"])

    sources = [
        ("CohereForAI/aya_dataset", None, None, "train", "Apache-2.0", True, "aya_dataset"),
        (
            "json",
            None,
            "hf://datasets/MBZUAI/Bactrian-X/data/ur.json.gz",
            "train",
            "CC-BY-4.0",
            True,
            "bactrian_x_ur",
        ),
        (
            "CohereLabs/aya_collection_language_split",
            "urdu",
            None,
            "train",
            "Apache-2.0",
            True,
            "aya_collection_ur",
        ),
    ]

    seen_hashes: set[str] = set()
    buffer: list[dict[str, Any]] = []
    seen_total = 0

    def flush(force: bool = False) -> None:
        nonlocal shard_idx
        while len(buffer) >= shard_size or (force and buffer):
            take = buffer[:shard_size]
            del buffer[:shard_size]
            shard_path = output_dir / f"instruct-{shard_idx:05d}.parquet"
            _upload_parquet(
                rows=take,
                schema=_instruct_schema(),
                local_path=shard_path,
                repo_id=repo_id,
                path_in_repo=f"data/instruct/{shard_path.name}",
                push_to_hub=push_to_hub,
                commit_message=f"Add {shard_path.name} (Ganjina v{STANDARD_VERSION} instruct)",
            )
            shard_idx += 1
            _save_checkpoint(
                ckpt_path,
                {
                    "seen_rows": seen_total,
                    "written_rows": written,
                    "shards_written": shard_idx,
                },
            )

    for ds_id, cfg, data_files, split_name, lic, perm, src_label in sources:
        try:
            if data_files:
                ds = load_dataset(
                    ds_id,
                    data_files=data_files,
                    split=split_name,
                    streaming=True,
                )
            elif cfg:
                ds = load_dataset(ds_id, cfg, split=split_name, streaming=True)
            else:
                ds = load_dataset(ds_id, split=split_name, streaming=True)
        except Exception as exc:
            print(f"Skipping {ds_id}: {exc}")
            continue

        for row in ds:
            if written >= max_rows:
                break
            seen_total += 1
            if seen_total <= skip_rows:
                continue

            if src_label == "aya_dataset":
                lang = str(row.get("language_code", row.get("language", ""))).lower()
                if "urd" not in lang and lang != "ur":
                    continue
                raw_prompt = str(row.get("inputs", "") or "")
                raw_resp = str(row.get("targets", "") or "")
            elif src_label == "aya_collection_ur":
                raw_prompt = str(row.get("inputs", "") or "")
                raw_resp = str(row.get("targets", "") or "")
            else:
                inst = str(row.get("instruction", "") or "")
                inp = str(row.get("input", "") or "")
                raw_prompt = f"{inst}\n{inp}".strip() if inp else inst
                raw_resp = str(row.get("output", "") or "")

            prompt = normalize_urdu_text(raw_prompt)
            resp = normalize_urdu_text(raw_resp)
            if len(prompt) < 10 or len(resp) < 30:
                continue

            resp_analysis = analyze_document(resp, tier="instruct", min_chars=30)
            if resp_analysis.script_purity < 0.85:
                continue
            ng_rep, ln_rep = compute_repeat_ratios(resp)
            if ng_rep > 0.20 or ln_rep > 0.25:
                continue
            combined = f"{prompt}\n{resp}"
            if decontam.is_contaminated(combined):
                continue

            dhash = hashlib.sha256(strip_diacritics(combined).encode("utf-8")).hexdigest()[:32]
            if dhash in seen_hashes:
                continue
            seen_hashes.add(dhash)

            buffer.append(
                {
                    "id": f"inst-{dhash[:16]}",
                    "prompt": prompt,
                    "response": resp,
                    "tier": "instruct",
                    "domain": classify_urdu_domain(resp),
                    "source": src_label,
                    "license": lic,
                    "is_permissive": perm,
                    "script_purity": round(resp_analysis.script_purity, 4),
                    "dedup_hash": dhash,
                    "standard_version": STANDARD_VERSION,
                }
            )
            written += 1
            if len(buffer) >= shard_size:
                flush()
        if written >= max_rows:
            break

    flush(force=True)
    return {
        "mode": "instruct",
        "rows_written": written,
        "shards_written": shard_idx,
    }


def build_parallel_split(
    repo_id: str,
    output_dir: Path,
    checkpoint_dir: Path,
    shard_size: int = 50000,
    max_rows: int = 500000,
    resume: bool = False,
    push_to_hub: bool = False,
) -> dict[str, Any]:
    from datasets import load_dataset

    eval_hashes_path = checkpoint_dir / "eval-13grams.json"
    decontam = (
        BenchmarkDecontaminator.load_hashes(eval_hashes_path)
        if eval_hashes_path.exists()
        else BenchmarkDecontaminator()
    )
    decontam.load_eval_and_benchmarks(include_hf_benchmarks=True)

    ckpt_path = checkpoint_dir / "parallel-checkpoint.json"
    ckpt = _load_checkpoint(ckpt_path, resume)
    skip_rows = int(ckpt["seen_rows"])
    written = int(ckpt["written_rows"])
    shard_idx = int(ckpt["shards_written"])

    seen_hashes: set[str] = set()
    buffer: list[dict[str, Any]] = []
    seen_total = 0

    def flush(force: bool = False) -> None:
        nonlocal shard_idx
        while len(buffer) >= shard_size or (force and buffer):
            take = buffer[:shard_size]
            del buffer[:shard_size]
            shard_path = output_dir / f"parallel-{shard_idx:05d}.parquet"
            _upload_parquet(
                rows=take,
                schema=_parallel_schema(),
                local_path=shard_path,
                repo_id=repo_id,
                path_in_repo=f"data/parallel/{shard_path.name}",
                push_to_hub=push_to_hub,
                commit_message=f"Add {shard_path.name} (Ganjina v{STANDARD_VERSION} parallel)",
            )
            shard_idx += 1
            _save_checkpoint(
                ckpt_path,
                {
                    "seen_rows": seen_total,
                    "written_rows": written,
                    "shards_written": shard_idx,
                },
            )

    sources = [
        ("Helsinki-NLP/opus-100", "en-ur", "train", "CC0-1.0", True, "opus100_en_ur"),
    ]
    for ds_id, cfg, split_name, lic, perm, src_label in sources:
        try:
            ds = load_dataset(ds_id, cfg, split=split_name, streaming=True)
        except Exception as exc:
            print(f"Skipping {ds_id}: {exc}")
            continue

        for row in ds:
            if written >= max_rows:
                break
            seen_total += 1
            if seen_total <= skip_rows:
                continue

            tr = row.get("translation", row)
            en_text = str(tr.get("en", "") or "").strip()
            ur_raw = str(tr.get("ur", "") or "").strip()
            if len(en_text) < 12 or len(ur_raw) < 12:
                continue
            ratio = len(ur_raw) / max(len(en_text), 1)
            if ratio < 0.30 or ratio > 3.50:
                continue

            ur_text = normalize_urdu_text(ur_raw)
            analysis = analyze_document(ur_text, tier="parallel", min_chars=12)
            if analysis.script_purity < 0.90:
                continue
            if decontam.is_contaminated(ur_text):
                continue

            dhash = hashlib.sha256(
                f"{en_text.lower()}||{strip_diacritics(ur_text)}".encode("utf-8")
            ).hexdigest()[:32]
            if dhash in seen_hashes:
                continue
            seen_hashes.add(dhash)

            buffer.append(
                {
                    "id": f"par-{dhash[:16]}",
                    "en": en_text,
                    "ur": ur_text,
                    "tier": "parallel",
                    "source": src_label,
                    "license": lic,
                    "is_permissive": perm,
                    "ur_script_purity": round(analysis.script_purity, 4),
                    "dedup_hash": dhash,
                    "standard_version": STANDARD_VERSION,
                }
            )
            written += 1
            if len(buffer) >= shard_size:
                flush()

    flush(force=True)
    return {
        "mode": "parallel",
        "rows_written": written,
        "shards_written": shard_idx,
    }


def build_gold1m_split(
    repo_id: str,
    output_dir: Path,
    checkpoint_dir: Path,
    shard_size: int = 25000,
    max_rows: int = 1000000,
    resume: bool = False,
    push_to_hub: bool = False,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    source_files = sorted(
        f
        for f in files
        if (
            f.startswith("data/tier1_heritage/")
            or f.startswith("data/tier2_knowledge/")
            or f.startswith("data/tier3_web_refined/")
        )
        and f.endswith(".parquet")
    )

    eval_hashes_path = checkpoint_dir / "eval-13grams.json"
    decontam = (
        BenchmarkDecontaminator.load_hashes(eval_hashes_path)
        if eval_hashes_path.exists()
        else BenchmarkDecontaminator()
    )
    decontam.load_eval_and_benchmarks(include_hf_benchmarks=True)

    ckpt_path = checkpoint_dir / "gold1m-checkpoint.json"
    ckpt = _load_checkpoint(ckpt_path, resume)
    skip_files = int(ckpt.get("files_processed", 0))
    written = int(ckpt["written_rows"])
    shard_idx = int(ckpt["shards_written"])

    lsh = MinHashLSHIndex()
    lsh_path = checkpoint_dir / "gold1m-minhash.json"
    if resume and lsh_path.exists():
        lsh = MinHashLSHIndex.load_checkpoint(lsh_path)

    buffer: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    files_done = 0

    def flush(force: bool = False) -> None:
        nonlocal shard_idx
        while len(buffer) >= shard_size or (force and buffer):
            take = buffer[:shard_size]
            del buffer[:shard_size]
            shard_path = output_dir / f"gold-{shard_idx:05d}.parquet"
            _upload_parquet(
                rows=take,
                schema=get_pyarrow_schema(),
                local_path=shard_path,
                repo_id=repo_id,
                path_in_repo=f"data/gold/{shard_path.name}",
                push_to_hub=push_to_hub,
                commit_message=f"Add {shard_path.name} (Ganjina v{STANDARD_VERSION} gold)",
            )
            shard_idx += 1
            lsh.save_checkpoint(lsh_path)
            _save_checkpoint(
                ckpt_path,
                {
                    "files_processed": files_done,
                    "seen_rows": written,
                    "written_rows": written,
                    "shards_written": shard_idx,
                },
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path in source_files:
            if written >= max_rows:
                break
            files_done += 1
            if files_done <= skip_files:
                continue

            local_file = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                token=token,
                local_dir=tmpdir,
            )
            rows = pq.read_table(local_file).to_pylist()
            for row in rows:
                if written >= max_rows:
                    break
                tier = str(row.get("tier", ""))
                purity = float(row.get("script_purity", 0.0))
                q_score = int(row.get("quality_score", 0))
                if tier == "web_refined" and (q_score < 4 or purity < 0.97):
                    continue
                if tier in {"heritage", "knowledge"} and purity < 0.95:
                    continue

                text = str(row.get("text", "") or "")
                cleaned_text, _ = clean_paragraphs_v3(text)
                if len(cleaned_text) < 200:
                    continue
                dhash = str(row.get("dedup_hash", ""))
                if dhash in seen_hashes or lsh.check_and_add(cleaned_text):
                    continue
                if decontam.is_contaminated(cleaned_text):
                    continue

                seen_hashes.add(dhash)
                row["text"] = cleaned_text
                row["domain"] = classify_urdu_domain(cleaned_text)
                buffer.append(row)
                written += 1
                if len(buffer) >= shard_size:
                    flush()

    flush(force=True)
    return {
        "mode": "gold1m",
        "rows_written": written,
        "shards_written": shard_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Ganjina v3.0 eval, instruct, parallel, and gold-1M splits.")
    parser.add_argument("--mode", choices=("eval", "instruct", "parallel", "gold1m"), required=True)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--output-dir", type=Path, default=Path("output/v3-splits"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("output/v3-checkpoints"))
    parser.add_argument("--shard-size", type=int, default=25000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    if args.mode == "eval":
        res = build_eval_split(
            repo_id=args.repo_id,
            output_dir=args.output_dir / "eval",
            checkpoint_dir=args.checkpoint_dir,
            max_rows=args.max_rows or 5000,
            push_to_hub=args.push_to_hub,
        )
    elif args.mode == "instruct":
        res = build_instruct_split(
            repo_id=args.repo_id,
            output_dir=args.output_dir / "instruct",
            checkpoint_dir=args.checkpoint_dir,
            shard_size=args.shard_size,
            max_rows=args.max_rows or 150000,
            resume=args.resume,
            push_to_hub=args.push_to_hub,
        )
    elif args.mode == "parallel":
        res = build_parallel_split(
            repo_id=args.repo_id,
            output_dir=args.output_dir / "parallel",
            checkpoint_dir=args.checkpoint_dir,
            shard_size=args.shard_size,
            max_rows=args.max_rows or 500000,
            resume=args.resume,
            push_to_hub=args.push_to_hub,
        )
    else:
        res = build_gold1m_split(
            repo_id=args.repo_id,
            output_dir=args.output_dir / "gold",
            checkpoint_dir=args.checkpoint_dir,
            shard_size=args.shard_size,
            max_rows=args.max_rows or 1000000,
            resume=args.resume,
            push_to_hub=args.push_to_hub,
        )

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
