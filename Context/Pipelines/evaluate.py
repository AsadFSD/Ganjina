from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID
from normalizer import analyze_document, compute_dedup_hash


def compute_language_model_metrics(
    total_nll_nats: float,
    total_tokens: int,
    total_utf8_bytes: int,
) -> dict[str, float]:
    safe_tokens = max(total_tokens, 1)
    safe_bytes = max(total_utf8_bytes, 1)
    mean_nll = total_nll_nats / safe_tokens
    perplexity = math.exp(min(mean_nll, 50.0))
    bits_per_byte = (total_nll_nats / math.log(2.0)) / safe_bytes
    return {
        "mean_nll": round(mean_nll, 4),
        "perplexity": round(perplexity, 4),
        "bits_per_byte": round(bits_per_byte, 4),
    }


def partition_train_eval(
    texts: list[str], eval_size: int = 200
) -> tuple[list[str], list[str]]:
    deduped: dict[str, str] = {}
    for text in texts:
        stripped = text.strip()
        if not stripped:
            continue
        key = compute_dedup_hash(stripped)
        if key not in deduped:
            deduped[key] = stripped

    ordered = [deduped[k] for k in sorted(deduped)]
    split_idx = min(eval_size, len(ordered))
    return ordered[:split_idx], ordered[split_idx:]


def format_ab_report(
    model_id: str,
    steps: int,
    eval_docs: int,
    raw_metrics: dict[str, float],
    ganjina_metrics: dict[str, float],
) -> dict[str, Any]:
    raw_ppl = raw_metrics.get("perplexity", 0.0) or 1.0
    ganjina_ppl = ganjina_metrics.get("perplexity", 0.0)
    raw_bpb = raw_metrics.get("bits_per_byte", 0.0) or 1.0
    ganjina_bpb = ganjina_metrics.get("bits_per_byte", 0.0)
    return {
        "model_id": model_id,
        "steps": int(steps),
        "eval_docs": int(eval_docs),
        "raw_web": raw_metrics,
        "ganjina_curated": ganjina_metrics,
        "ppl_reduction_pct": round(((raw_ppl - ganjina_ppl) / raw_ppl) * 100.0, 2),
        "bpb_reduction_pct": round(((raw_bpb - ganjina_bpb) / raw_bpb) * 100.0, 2),
    }


def evaluate_causal_lm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 512,
    device: str = "cuda",
) -> dict[str, float]:
    import torch

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss_val = float(outputs.loss.item())
            num_pred_tokens = int(input_ids.shape[1] - 1)
            total_nll += loss_val * num_pred_tokens
            total_tokens += num_pred_tokens
            decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            total_bytes += len(decoded.encode("utf-8"))

    return compute_language_model_metrics(total_nll, total_tokens, total_bytes)


def train_and_evaluate_variant(
    model_id: str,
    train_texts: list[str],
    eval_texts: list[str],
    steps: int = 300,
    batch_size: int = 4,
    lr: float = 2e-5,
    max_length: int = 512,
) -> dict[str, float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    step = 0
    idx = 0
    total = len(train_texts)
    while step < steps and total > 0:
        batch_texts = [train_texts[(idx + i) % total] for i in range(batch_size)]
        idx += batch_size
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        optimizer.zero_grad()
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()
        optimizer.step()
        step += 1

    metrics = evaluate_causal_lm(model, tokenizer, eval_texts, max_length=max_length, device=device)
    del model, optimizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate causal LM perplexity and run raw vs Ganjina A/B pretraining checks."
    )
    parser.add_argument("--mode", choices=("eval", "ab"), default="eval")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-docs", type=int, default=200)
    parser.add_argument("--train-docs", type=int, default=5000)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("output/evaluation-report.json"),
    )
    args = parser.parse_args()

    from datasets import load_dataset
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Sampling {args.eval_docs} held-out docs from {args.repo_id} (heritage/knowledge)...")
    ds_ganjina = load_dataset(args.repo_id, split="train", streaming=True)
    held_out_pool: list[str] = []
    train_ganjina: list[str] = []
    for row in ds_ganjina:
        tier = str(row.get("tier", ""))
        q_score = int(row.get("quality_score", 0))
        text = str(row.get("text", "") or "")
        if not text:
            continue
        if tier in ("heritage", "knowledge") and len(held_out_pool) < args.eval_docs * 2:
            held_out_pool.append(text)
        elif q_score >= 4 and len(train_ganjina) < args.train_docs:
            train_ganjina.append(text)
        if len(held_out_pool) >= args.eval_docs * 2 and (
            args.mode == "eval" or len(train_ganjina) >= args.train_docs
        ):
            break

    eval_texts, extra_train = partition_train_eval(held_out_pool, eval_size=args.eval_docs)
    if args.mode == "eval":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForCausalLM.from_pretrained(args.model).to(device)
        metrics = evaluate_causal_lm(mdl, tok, eval_texts, device=device)
        report: dict[str, Any] = {
            "mode": "eval",
            "model_id": args.model,
            "eval_docs": len(eval_texts),
            "ganjina_curated": metrics,
        }
    else:
        ds_raw = load_dataset("HuggingFaceFW/fineweb-2", "urd_Arab", split="train", streaming=True)
        eval_hashes = {compute_dedup_hash(t) for t in eval_texts}
        raw_train: list[str] = []
        for row in ds_raw:
            text = str(row.get("text", "") or "")
            if len(text) < 200:
                continue
            if compute_dedup_hash(analyze_document(text, min_chars=0).normalized_text) in eval_hashes:
                continue
            raw_train.append(text)
            if len(raw_train) >= args.train_docs:
                break

        ganjina_train_set = (extra_train + train_ganjina)[: args.train_docs]
        print(f"Running A/B continued pretraining on {args.model} ({args.steps} steps each)...")
        raw_metrics = train_and_evaluate_variant(
            args.model, raw_train, eval_texts, steps=args.steps
        )
        ganjina_metrics = train_and_evaluate_variant(
            args.model, ganjina_train_set, eval_texts, steps=args.steps
        )
        report = format_ab_report(
            model_id=args.model,
            steps=args.steps,
            eval_docs=len(eval_texts),
            raw_metrics=raw_metrics,
            ganjina_metrics=ganjina_metrics,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    report_str = json.dumps(report, ensure_ascii=False, indent=2)
    args.output_json.write_text(report_str, encoding="utf-8")
    print(report_str)


if __name__ == "__main__":
    main()
