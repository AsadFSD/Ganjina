from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from normalizer import analyze_document

NON_URDU_CODEPOINTS_RE = re.compile(r"[\u0643\u06aa\u064a\u0649\u0647\u06d5\u06c0\u0629]")
INVISIBLES_RE = re.compile(
    r"[\ufeff\u00ad\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


def compute_normalization_impact(raw_texts: list[str]) -> dict[str, Any]:
    docs_sampled = len(raw_texts)
    if docs_sampled == 0:
        return {
            "docs_sampled": 0,
            "docs_modified_pct": 0.0,
            "arabic_codepoints_fixed": 0,
            "invisibles_stripped": 0,
            "pii_redactions": 0,
            "mean_script_purity_after": 0.0,
        }

    modified_docs = 0
    arabic_fixed = 0
    invisibles_stripped = 0
    pii_redactions = 0
    purity_sum = 0.0

    for raw in raw_texts:
        arabic_fixed += len(NON_URDU_CODEPOINTS_RE.findall(raw))
        invisibles_stripped += len(INVISIBLES_RE.findall(raw))
        res = analyze_document(raw, tier="web_refined", min_chars=0)
        if res.normalized_text != raw.strip():
            modified_docs += 1
        pii_redactions += res.pii_redacted_count
        purity_sum += res.script_purity

    return {
        "docs_sampled": docs_sampled,
        "docs_modified_pct": round((modified_docs / docs_sampled) * 100.0, 2),
        "arabic_codepoints_fixed": arabic_fixed,
        "invisibles_stripped": invisibles_stripped,
        "pii_redactions": pii_redactions,
        "mean_script_purity_after": round(purity_sum / docs_sampled, 4),
    }


def benchmark_tokenizer_fertility(
    raw_texts: list[str],
    norm_texts: list[str],
    tokenizer_id: str = "Qwen/Qwen2.5-0.5B",
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    total_words_before = sum(len(t.split()) for t in raw_texts) or 1
    total_words_after = sum(len(t.split()) for t in norm_texts) or 1

    tokens_before = sum(
        len(ids) for ids in tokenizer(raw_texts, add_special_tokens=False)["input_ids"]
    )
    tokens_after = sum(
        len(ids) for ids in tokenizer(norm_texts, add_special_tokens=False)["input_ids"]
    )

    tpw_before = tokens_before / total_words_before
    tpw_after = tokens_after / total_words_after
    saved = tokens_before - tokens_after
    reduction_pct = (saved / tokens_before * 100.0) if tokens_before else 0.0

    return {
        "tokenizer_id": tokenizer_id,
        "tokens_before": int(tokens_before),
        "tokens_after": int(tokens_after),
        "total_tokens_saved": int(saved),
        "tokens_per_word_before": round(tpw_before, 4),
        "tokens_per_word_after": round(tpw_after, 4),
        "token_reduction_pct": round(reduction_pct, 2),
    }


def compare_tokenizers(texts: list[str], tokenizer_ids: list[str]) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    total_words = sum(len(t.split()) for t in texts) or 1
    total_chars = sum(len(t) for t in texts) or 1
    rows: list[dict[str, Any]] = []

    for tok_id in tokenizer_ids:
        tok = AutoTokenizer.from_pretrained(tok_id)
        total_tokens = sum(
            len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]
        )
        rows.append(
            {
                "tokenizer_id": tok_id,
                "total_tokens": int(total_tokens),
                "tokens_per_word": round(total_tokens / total_words, 4),
                "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Ganjina v2.0 normalization & tokenizer fertility on FineWeb-2 Urdu."
    )
    parser.add_argument("--max-docs", type=int, default=2000)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--extra-tokenizers", nargs="*", default=[])
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("output/benchmark-report.json"),
    )
    args = parser.parse_args()

    from datasets import load_dataset

    print(f"Sampling {args.max_docs} raw docs from HuggingFaceFW/fineweb-2 (urd_Arab)...")
    ds = load_dataset("HuggingFaceFW/fineweb-2", "urd_Arab", split="train", streaming=True)
    raw_texts: list[str] = []
    for row in ds:
        text = str(row.get("text", "") or "")
        if text.strip():
            raw_texts.append(text)
        if len(raw_texts) >= args.max_docs:
            break

    impact = compute_normalization_impact(raw_texts)
    norm_texts = [analyze_document(t, tier="web_refined", min_chars=0).normalized_text for t in raw_texts]
    fertility = benchmark_tokenizer_fertility(raw_texts, norm_texts, tokenizer_id=args.tokenizer)

    report: dict[str, Any] = {**impact, **fertility}
    if args.extra_tokenizers:
        report["tokenizer_comparison"] = compare_tokenizers(
            norm_texts,
            [args.tokenizer, *args.extra_tokenizers],
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    report_str = json.dumps(report, ensure_ascii=False, indent=2)
    args.output_json.write_text(report_str, encoding="utf-8")
    print(report_str)


if __name__ == "__main__":
    main()
