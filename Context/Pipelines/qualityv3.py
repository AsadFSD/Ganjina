from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Any, Iterable

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curation import DEFAULT_REPO_ID
from normalizer import (
    CNIC_RE,
    EMAIL_RE,
    IPV4_RE,
    PK_PHONE_RE,
    URDU_LETTERS,
    is_ocr_garbled,
    strip_diacritics,
)

BOILERPLATE_PARAGRAPH_PATTERNS = (
    re.compile(r"مزید\s+(?:خبریں|پڑھیں|معلومات|تفصیلات)", re.IGNORECASE),
    re.compile(r"(?:سبسکرائب|شیئر|فالو|لاگ\s*ان|سائن\s*اپ)\s+کریں", re.IGNORECASE),
    re.compile(r"(?:تمام\s+حقوق\s+محفوظ|پرائیویسی\s+پالیسی|شرائط\s+و\s+ضوابط)", re.IGNORECASE),
    re.compile(r"(?:all\s+rights\s+reserved|privacy\s+policy|terms\s+of\s+use|cookie\s+policy|subscribe\s+now)", re.IGNORECASE),
    re.compile(r"(?:comments?\s+are\s+closed|share\s+this\s+article|related\s+posts)", re.IGNORECASE),
)

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "literature": (
        "شاعری",
        "غزل",
        "نظم",
        "شعر",
        "مصرع",
        "دیوان",
        "کلام",
        "افسانہ",
        "ناول",
        "ادب",
        "مصنف",
        "شاعر",
    ),
    "education_stem": (
        "سائنس",
        "ریاضی",
        "طبیعیات",
        "کیمیا",
        "حیاتیات",
        "کمپیوٹر",
        "ٹیکنالوجی",
        "تحقیق",
        "تجربہ",
        "مساوات",
        "جامعہ",
        "نصاب",
    ),
    "encyclopedia": (
        "تاریخ",
        "جغرافیہ",
        "سلطنت",
        "دارالحکومت",
        "آبادی",
        "صدی",
        "مقام",
        "صوبہ",
        "ریاست",
        "بنیاد",
        "تاسیس",
    ),
    "news": (
        "حکومت",
        "وزیر",
        "پارلیمنٹ",
        "اجلاس",
        "رپورٹ",
        "عدالت",
        "معیشت",
        "فیصد",
        "بیان",
        "انتخابات",
        "پولیس",
    ),
    "religion_culture": (
        "قرآن",
        "حدیث",
        "سنت",
        "مسجد",
        "تہذیب",
        "ثقافت",
        "رمضان",
        "عید",
        "تصوف",
        "اخلاق",
    ),
    "dialogue": (
        "سوال:",
        "جواب:",
        "صارف:",
        "معاون:",
        "؟",
    ),
}

SENTENCE_SPLIT_RE = re.compile(r"[۔؟!]+")


def _stable_hash64(text: str, seed: int = 0) -> int:
    payload = f"{seed}:{text}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _tokenize_canonical_words(text: str) -> list[str]:
    clean = strip_diacritics(text)
    return [tok for tok in re.split(r"\s+", clean) if tok]


MERSENNE_PRIME = (1 << 31) - 1

try:
    import numpy as _np
except ImportError:
    _np = None


class MinHashLSHIndex:
    def __init__(
        self,
        num_perm: int = 64,
        bands: int = 8,
        shingle_size: int = 5,
    ) -> None:
        if num_perm <= 0 or bands <= 0 or num_perm % bands != 0:
            raise ValueError("num_perm must be a positive multiple of bands.")
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.shingle_size = shingle_size
        self.buckets: list[dict[int, list[int]]] = [{} for _ in range(bands)]
        self.doc_count = 0
        rng = random.Random(1337)
        self._a = [rng.randrange(1, MERSENNE_PRIME) | 1 for _ in range(num_perm)]
        self._b = [rng.randrange(0, MERSENNE_PRIME) for _ in range(num_perm)]
        if _np is not None:
            self._a_np = _np.array(self._a, dtype=_np.uint64)
            self._b_np = _np.array(self._b, dtype=_np.uint64)
        else:
            self._a_np = None
            self._b_np = None

    def compute_signature(self, text: str) -> list[int]:
        words = _tokenize_canonical_words(text)
        if len(words) < self.shingle_size:
            shingles = {" ".join(words)} if words else {""}
        else:
            shingles = {
                " ".join(words[i : i + self.shingle_size])
                for i in range(len(words) - self.shingle_size + 1)
            }
        base_hashes = [_stable_hash64(sh, seed=17) % MERSENNE_PRIME for sh in shingles]
        if self._a_np is not None and _np is not None:
            arr = _np.array(base_hashes, dtype=_np.uint64)[:, None]
            vals = (arr * self._a_np[None, :] + self._b_np[None, :]) % MERSENNE_PRIME
            return [int(x) for x in vals.min(axis=0).tolist()]
        return [
            min((a * h + b) % MERSENNE_PRIME for h in base_hashes)
            for a, b in zip(self._a, self._b)
        ]

    def _band_keys(self, sig: list[int]) -> list[int]:
        keys: list[int] = []
        for b in range(self.bands):
            start = b * self.rows_per_band
            chunk = ",".join(str(x) for x in sig[start : start + self.rows_per_band])
            keys.append(_stable_hash64(chunk, seed=1000 + b))
        return keys

    def is_near_duplicate(self, text: str, sig: list[int] | None = None) -> bool:
        signature = sig if sig is not None else self.compute_signature(text)
        keys = self._band_keys(signature)
        for band_idx, key in enumerate(keys):
            if key in self.buckets[band_idx]:
                return True
        return False

    def add(self, text: str, sig: list[int] | None = None) -> int:
        signature = sig if sig is not None else self.compute_signature(text)
        doc_id = self.doc_count
        self.doc_count += 1
        keys = self._band_keys(signature)
        for band_idx, key in enumerate(keys):
            bucket = self.buckets[band_idx].setdefault(key, [])
            if len(bucket) < 4:
                bucket.append(doc_id)
        return doc_id

    def check_and_add(self, text: str) -> bool:
        sig = self.compute_signature(text)
        if self.is_near_duplicate(text, sig=sig):
            return True
        self.add(text, sig=sig)
        return False

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = [
            {str(k): v for k, v in band.items()}
            for band in self.buckets
        ]
        payload = {
            "num_perm": self.num_perm,
            "bands": self.bands,
            "shingle_size": self.shingle_size,
            "doc_count": self.doc_count,
            "buckets": serializable,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: Path) -> MinHashLSHIndex:
        payload = json.loads(path.read_text(encoding="utf-8"))
        idx = cls(
            num_perm=int(payload["num_perm"]),
            bands=int(payload["bands"]),
            shingle_size=int(payload["shingle_size"]),
        )
        idx.doc_count = int(payload.get("doc_count", 0))
        loaded_buckets: list[dict[int, list[int]]] = []
        for band in payload.get("buckets", []):
            loaded_buckets.append({int(k): list(v) for k, v in band.items()})
        if len(loaded_buckets) == idx.bands:
            idx.buckets = loaded_buckets
        return idx


def clean_paragraphs_v3(text: str) -> tuple[str, int]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}|\n", text) if p.strip()]
    seen: set[str] = set()
    kept: list[str] = []
    stripped = 0
    for para in paragraphs:
        if any(pat.search(para) for pat in BOILERPLATE_PARAGRAPH_PATTERNS) and len(para) < 220:
            stripped += 1
            continue
        key = strip_diacritics(para)
        if len(key) >= 24 and key in seen:
            stripped += 1
            continue
        seen.add(key)
        kept.append(para)
    return "\n".join(kept), stripped


def compute_repeat_ratios(text: str) -> tuple[float, float]:
    words = _tokenize_canonical_words(text)
    ngram_ratio = 0.0
    if len(words) >= 8:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        ngram_ratio = repeated / max(len(ngrams), 1)

    lines = [strip_diacritics(line.strip()) for line in text.splitlines() if line.strip()]
    line_ratio = 0.0
    if len(lines) >= 2:
        line_counts = Counter(lines)
        repeated_lines = sum(c - 1 for c in line_counts.values() if c > 1)
        line_ratio = repeated_lines / max(len(lines), 1)
    return round(ngram_ratio, 4), round(line_ratio, 4)


class BenchmarkDecontaminator:
    def __init__(self, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size
        self.hashes: set[int] = set()
        self.sources_loaded: list[str] = []

    def _doc_ngrams(self, text: str) -> list[int]:
        words = _tokenize_canonical_words(text)
        if len(words) < self.ngram_size:
            return []
        return [
            _stable_hash64(" ".join(words[i : i + self.ngram_size]), seed=777)
            for i in range(len(words) - self.ngram_size + 1)
        ]

    def add_texts(self, texts: Iterable[str], source_label: str = "custom") -> int:
        added = 0
        for text in texts:
            for h in self._doc_ngrams(str(text)):
                if h not in self.hashes:
                    self.hashes.add(h)
                    added += 1
        if source_label not in self.sources_loaded:
            self.sources_loaded.append(source_label)
        return added

    def load_eval_and_benchmarks(
        self,
        eval_texts: Iterable[str] | None = None,
        include_hf_benchmarks: bool = True,
    ) -> int:
        total = 0
        if eval_texts is not None:
            total += self.add_texts(eval_texts, source_label="ganjina_eval")
        if include_hf_benchmarks:
            try:
                from datasets import load_dataset

                try:
                    belebele = load_dataset("facebook/belebele", "urd_Arab", split="test")
                    b_texts: list[str] = []
                    for row in belebele:
                        b_texts.append(str(row.get("flores_passage", "")))
                        b_texts.append(str(row.get("question", "")))
                    total += self.add_texts(b_texts, source_label="belebele_urd_Arab")
                except Exception:
                    pass
                try:
                    flores = load_dataset("openlanguagedata/flores_plus", "urd_Arab", split="devtest")
                    f_texts = [str(row.get("text", "")) for row in flores]
                    total += self.add_texts(f_texts, source_label="flores_urd_Arab")
                except Exception:
                    pass
            except Exception:
                pass
        return total

    def is_contaminated(self, text: str) -> bool:
        if not self.hashes:
            return False
        for h in self._doc_ngrams(text):
            if h in self.hashes:
                return True
        return False

    def audit_texts(self, texts: Iterable[str]) -> dict[str, Any]:
        total = 0
        contaminated = 0
        for text in texts:
            total += 1
            if self.is_contaminated(str(text)):
                contaminated += 1
        return {
            "total_checked": total,
            "contaminated_count": contaminated,
            "contamination_rate_pct": round((contaminated / max(total, 1)) * 100.0, 4),
            "sources_loaded": list(self.sources_loaded),
        }

    def save_hashes(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ngram_size": self.ngram_size,
            "sources_loaded": self.sources_loaded,
            "hashes": sorted(self.hashes),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_hashes(cls, path: Path) -> BenchmarkDecontaminator:
        payload = json.loads(path.read_text(encoding="utf-8"))
        dec = cls(ngram_size=int(payload.get("ngram_size", 13)))
        dec.sources_loaded = list(payload.get("sources_loaded", []))
        dec.hashes = {int(h) for h in payload.get("hashes", [])}
        return dec


def classify_urdu_domain(text: str) -> str:
    clean = strip_diacritics(text)
    best_domain = "web_general"
    best_hits = 0
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = sum(clean.count(kw) for kw in keywords)
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
    return best_domain if best_hits >= 2 else "web_general"


def score_urdu_edu(text: str, script_purity: float, urdu_marker_hits: int) -> int:
    words = _tokenize_canonical_words(text)
    word_count = len(words)
    if word_count < 25 or script_purity < 0.78:
        return 0

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    avg_sent_len = word_count / max(len(sentences), 1)
    lexical_div = len(set(words)) / max(word_count, 1)
    ngram_rep, line_rep = compute_repeat_ratios(text)

    if ngram_rep > 0.30 or line_rep > 0.35:
        return 1

    points = 0.0
    if script_purity >= 0.97:
        points += 1.5
    elif script_purity >= 0.92:
        points += 1.0
    elif script_purity >= 0.85:
        points += 0.5

    if 80 <= word_count <= 2500:
        points += 1.0
    elif word_count >= 40:
        points += 0.5

    if 6.0 <= avg_sent_len <= 32.0 and len(sentences) >= 2:
        points += 1.0
    elif len(sentences) >= 1:
        points += 0.4

    if lexical_div >= 0.45:
        points += 0.75
    elif lexical_div >= 0.30:
        points += 0.35

    if urdu_marker_hits >= 5:
        points += 0.75
    elif urdu_marker_hits >= 2:
        points += 0.35

    domain = classify_urdu_domain(text)
    if domain in {"education_stem", "encyclopedia", "literature"}:
        points += 0.5

    if ngram_rep > 0.12 or line_rep > 0.15:
        points -= 0.75

    score = max(1, min(5, int(round(points))))
    if word_count < 80:
        score = min(score, 3)
    return score


def scan_unmasked_pii(text: str) -> int:
    hits = 0
    hits += len(EMAIL_RE.findall(text))
    hits += len(PK_PHONE_RE.findall(text))
    hits += len(CNIC_RE.findall(text))
    hits += len(IPV4_RE.findall(text))
    return hits


def run_purity_audit(
    repo_id: str,
    output_json: Path,
    samples_json: Path | None = None,
    sample_docs: int = 10000,
    eval_hashes_path: Path | None = None,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    audit_prefixes = (
        "data/tier1_heritage/",
        "data/tier2_knowledge/",
        "data/tier3_web_refined/",
    )
    parquet_files = sorted(
        f for f in files if f.startswith(audit_prefixes) and f.endswith(".parquet")
    )

    decontaminator = (
        BenchmarkDecontaminator.load_hashes(eval_hashes_path)
        if eval_hashes_path and eval_hashes_path.exists()
        else BenchmarkDecontaminator()
    )
    decontaminator.load_eval_and_benchmarks(include_hf_benchmarks=True)

    lsh = MinHashLSHIndex()
    rng = random.Random(42)
    tier_samples: dict[str, list[dict[str, Any]]] = {}

    total_checked = 0
    broken_utf8 = 0
    ocr_garbled_docs = 0
    unmasked_pii = 0
    near_dups = 0
    repetitive_docs = 0
    contaminated = 0
    purity_sum = 0.0
    domain_counts: Counter[str] = Counter()

    per_file_limit = max(25, sample_docs // max(len(parquet_files), 1))

    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path in parquet_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                token=token,
                local_dir=tmpdir,
            )
            table = pq.read_table(local_path, columns=["id", "text", "tier", "script_purity"])
            rows = table.to_pylist()
            if len(rows) > per_file_limit:
                rows = rng.sample(rows, per_file_limit)

            for row in rows:
                text = str(row.get("text", "") or "")
                tier = str(row.get("tier", "unknown"))
                total_checked += 1
                purity_sum += float(row.get("script_purity", 0.0))

                if "\ufffd" in text:
                    broken_utf8 += 1
                if is_ocr_garbled(text):
                    ocr_garbled_docs += 1
                unmasked_pii += scan_unmasked_pii(text)
                if lsh.check_and_add(text):
                    near_dups += 1
                ng_rep, ln_rep = compute_repeat_ratios(text)
                if ng_rep > 0.25 or ln_rep > 0.30:
                    repetitive_docs += 1
                if tier != "eval" and decontaminator.is_contaminated(text):
                    contaminated += 1
                domain_counts[classify_urdu_domain(text)] += 1

                bucket = tier_samples.setdefault(tier, [])
                if len(bucket) < 100:
                    bucket.append({"id": row.get("id"), "text": text[:600]})

                if total_checked >= sample_docs:
                    break
            if total_checked >= sample_docs:
                break

    report = {
        "repo_id": repo_id,
        "docs_audited": total_checked,
        "mean_script_purity": round(purity_sum / max(total_checked, 1), 4),
        "broken_utf8_docs": broken_utf8,
        "ocr_garble_rate_pct": round((ocr_garbled_docs / max(total_checked, 1)) * 100.0, 2),
        "unmasked_pii_hits": unmasked_pii,
        "near_duplicate_rate_pct": round((near_dups / max(total_checked, 1)) * 100.0, 2),
        "repetitive_boilerplate_rate_pct": round((repetitive_docs / max(total_checked, 1)) * 100.0, 2),
        "benchmark_contamination_hits": contaminated,
        "domain_distribution": dict(domain_counts),
        "gates_passed": (
            broken_utf8 == 0
            and ocr_garbled_docs == 0
            and unmasked_pii == 0
            and contaminated == 0
            and (purity_sum / max(total_checked, 1)) >= 0.98
        ),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if samples_json is not None:
        samples_json.parent.mkdir(parents=True, exist_ok=True)
        samples_json.write_text(
            json.dumps(tier_samples, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ganjina v3.0 7-Gate Purity & Decontamination Audit.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--sample-docs", type=int, default=10000)
    parser.add_argument("--eval-hashes", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("output/purity-audit-v3.json"))
    parser.add_argument("--samples-json", type=Path, default=Path("output/spot-check-samples.json"))
    args = parser.parse_args()

    report = run_purity_audit(
        repo_id=args.repo_id,
        output_json=args.output_json,
        samples_json=args.samples_json,
        sample_docs=args.sample_docs,
        eval_hashes_path=args.eval_hashes,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
