from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID
from normalizer import compute_metrics, is_ocr_garbled

DEFAULT_PREFIXES = (
    "data/tier1_heritage/",
    "data/tier2_knowledge/",
    "data/tier3_web_refined/",
    "data/instruct/",
)


def _should_keep_text(text: str) -> bool:
    if not text:
        return False
    if is_ocr_garbled(text):
        return False
    metrics = compute_metrics(text)
    if metrics["non_urdu_regional_ratio"] > 0.05:
        return False
    if metrics["word_count"] >= 30 and (metrics["urdu_marker_hits"] / metrics["word_count"]) < 0.08:
        return False
    if (
        metrics["shahmukhi_marker_hits"] >= 3
        and metrics["shahmukhi_marker_hits"] >= metrics["urdu_marker_hits"]
    ):
        return False
    return True


def scrub_parquet_file(
    local_path: Path,
    output_path: Path,
    is_instruct: bool = False,
    unescape_newlines: bool = False,
) -> tuple[int, int, bool]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(local_path)
    rows = table.to_pylist()
    kept_rows: list[dict[str, Any]] = []
    changed = False
    col = "response" if is_instruct else "text"

    for row in rows:
        val = str(row.get(col, "") or "")
        if unescape_newlines and "\\n" in val:
            val = val.replace("\\n", "\n")
            row[col] = val
            changed = True
        if _should_keep_text(val):
            kept_rows.append(row)
        else:
            changed = True

    if kept_rows:
        out_table = pa.Table.from_pylist(kept_rows, schema=table.schema)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_table, output_path, compression="snappy")

    return len(rows), len(kept_rows), changed


def scrub_hub_repo(
    repo_id: str,
    checkpoint_dir: Path,
    resume: bool = False,
    push_to_hub: bool = False,
    prefixes: tuple[str, ...] = DEFAULT_PREFIXES,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(
        f for f in files if f.startswith(prefixes) and f.endswith(".parquet")
    )

    ckpt_path = checkpoint_dir / "scrub-v3-done.json"
    done_files: set[str] = set()
    if resume and ckpt_path.exists():
        done_files = set(json.loads(ckpt_path.read_text(encoding="utf-8")))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shards_scanned = 0
    shards_updated = 0
    total_before = 0
    total_after = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for rel in parquet_files:
            if rel in done_files:
                continue
            shards_scanned += 1
            local_in = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    repo_type="dataset",
                    token=token,
                    local_dir=str(tmp_root / "in"),
                )
            )
            local_out = tmp_root / "out" / Path(rel).name
            is_instruct = rel.startswith("data/instruct/")
            unescape_newlines = "madlad400" in rel

            before, after, changed = scrub_parquet_file(
                local_in,
                local_out,
                is_instruct=is_instruct,
                unescape_newlines=unescape_newlines,
            )
            total_before += before
            total_after += after
            dropped = before - after

            if changed:
                shards_updated += 1
                print(f"{rel}: {before} -> {after} (-{dropped})", flush=True)
                if push_to_hub:
                    if after == 0:
                        api.delete_file(
                            path_in_repo=rel,
                            repo_id=repo_id,
                            repo_type="dataset",
                            commit_message=f"Remove empty garbled shard {Path(rel).name}",
                        )
                    else:
                        api.upload_file(
                            path_or_fileobj=str(local_out),
                            path_in_repo=rel,
                            repo_id=repo_id,
                            repo_type="dataset",
                            commit_message=f"Scrub OCR garble from {Path(rel).name}",
                        )
            else:
                print(f"{rel}: {before} clean (unchanged)", flush=True)

            if local_in.exists():
                local_in.unlink()
            if local_out.exists():
                local_out.unlink()

            done_files.add(rel)
            ckpt_path.write_text(
                json.dumps(sorted(done_files), indent=2),
                encoding="utf-8",
            )

    summary = {
        "repo_id": repo_id,
        "shards_scanned": shards_scanned,
        "shards_updated": shards_updated,
        "total_before": total_before,
        "total_after": total_after,
        "total_dropped": total_before - total_after,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrub OCR garble and non-Urdu leakage on Hub.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/ganjina-v3/checkpoints"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    scrub_hub_repo(
        repo_id=args.repo_id,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
