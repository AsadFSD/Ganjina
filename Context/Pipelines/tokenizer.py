from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Iterator

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID
from normalizer import normalize_urdu_text

SPECIAL_TOKENS = ["<|endoftext|>", "<|padding|>", "[EMAIL]", "[PHONE]", "[CNIC]", "[IP]"]


def iter_clean_training_texts(
    texts: Iterable[str], min_chars: int = 80
) -> Iterator[str]:
    for text in texts:
        cleaned = normalize_urdu_text(str(text), preserve_diacritics=True)
        if len(cleaned) >= min_chars:
            yield cleaned


def summarize_fertility(
    texts: list[str],
    encode_fn: Callable[[str], list[int]],
    label: str,
) -> dict[str, Any]:
    total_words = sum(len(t.split()) for t in texts) or 1
    total_chars = sum(len(t) for t in texts) or 1
    total_tokens = sum(len(encode_fn(t)) for t in texts)
    return {
        "tokenizer": label,
        "docs": len(texts),
        "words": int(total_words),
        "chars": int(total_chars),
        "tokens": int(total_tokens),
        "tokens_per_word": round(total_tokens / total_words, 4),
        "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
    }


def train_nastaliq_tokenizer(
    texts: Iterable[str],
    output_dir: Path,
    vocab_size: int = 32768,
    min_frequency: int = 2,
) -> Path:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    output_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(iter_clean_training_texts(texts), trainer=trainer)

    raw_path = output_dir / "tokenizer.json"
    tok.save(str(raw_path))

    try:
        from transformers import PreTrainedTokenizerFast

        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            eos_token="<|endoftext|>",
            pad_token="<|padding|>",
            additional_special_tokens=["[EMAIL]", "[PHONE]", "[CNIC]", "[IP]"],
        )
        fast.save_pretrained(output_dir)
    except Exception:
        pass

    return output_dir


def stream_ganjina_texts(
    repo_id: str = DEFAULT_REPO_ID,
    max_docs: int = 250000,
    min_quality: int = 4,
) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(repo_id, split="train", streaming=True)
    yielded = 0
    for row in ds:
        tier = str(row.get("tier", ""))
        q_score = int(row.get("quality_score", 0))
        if tier in ("heritage", "knowledge") or q_score >= min_quality:
            text = str(row.get("text", "") or "")
            if text:
                yield text
                yielded += 1
                if yielded >= max_docs:
                    break


def load_local_texts(path: Path, max_docs: int) -> list[str]:
    if path.suffix.lower() == ".json":
        items = json.loads(path.read_text(encoding="utf-8"))
        return [str(item.get("text", item)) for item in items[:max_docs]]
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:max_docs]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a native Nastaliq Urdu BPE tokenizer on Ganjina and measure fertility."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--local-file", type=Path, default=None)
    parser.add_argument("--max-docs", type=int, default=250000)
    parser.add_argument("--min-quality", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--baseline-tokenizer", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--output-dir", type=Path, default=Path("output/tokenizer"))
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-id", default="Asadbuilds/GanjinaUrdu-Tokenizer")
    args = parser.parse_args()

    if args.local_file is not None:
        sample_texts = load_local_texts(args.local_file, args.max_docs)
    else:
        print(f"Streaming up to {args.max_docs:,} texts from {args.repo_id}...")
        sample_texts = list(
            stream_ganjina_texts(
                repo_id=args.repo_id,
                max_docs=args.max_docs,
                min_quality=args.min_quality,
            )
        )

    eval_slice = list(iter_clean_training_texts(sample_texts[:2000]))
    trained_dir = train_nastaliq_tokenizer(
        sample_texts,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
    )

    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    native_tok = Tokenizer.from_file(str(trained_dir / "tokenizer.json"))
    native_summary = summarize_fertility(
        eval_slice,
        lambda t: native_tok.encode(t).ids,
        label=f"Ganjina-Urdu-BPE-{args.vocab_size}",
    )

    baseline_tok = AutoTokenizer.from_pretrained(args.baseline_tokenizer)
    baseline_summary = summarize_fertility(
        eval_slice,
        lambda t: baseline_tok(t, add_special_tokens=False)["input_ids"],
        label=args.baseline_tokenizer,
    )

    tpw_base = baseline_summary["tokens_per_word"] or 1.0
    tpw_native = native_summary["tokens_per_word"]
    fertility_gain_pct = round(((tpw_base - tpw_native) / tpw_base) * 100.0, 2)

    report = {
        "vocab_size": args.vocab_size,
        "train_docs": len(sample_texts),
        "eval_docs": len(eval_slice),
        "baseline": baseline_summary,
        "native": native_summary,
        "fertility_improvement_pct": fertility_gain_pct,
    }
    report_path = args.output_dir / "tokenizer-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN environment variable is required when --push-to-hub is set.")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.hub_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.hub_id,
            repo_type="model",
            commit_message=f"Publish Ganjina Urdu BPE tokenizer (vocab {args.vocab_size})",
        )
        print(f"Uploaded tokenizer -> https://huggingface.co/{args.hub_id}")


if __name__ == "__main__":
    main()
