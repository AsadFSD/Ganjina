from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

STANDARD_VERSION = "3.0.0"

URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",
        "\u06aa": "\u06a9",
        "\u064a": "\u06cc",
        "\u0649": "\u06cc",
        "\u0647": "\u06c1",
        "\u06d5": "\u06c1",
        "\u06c0": "\u06c2",
        "\u0629": "\u06c3",
        "\u0660": "\u06f0",
        "\u0661": "\u06f1",
        "\u0662": "\u06f2",
        "\u0663": "\u06f3",
        "\u0664": "\u06f4",
        "\u0665": "\u06f5",
        "\u0666": "\u06f6",
        "\u0667": "\u06f7",
        "\u0668": "\u06f8",
        "\u0669": "\u06f9",
    }
)

PERSO_ARABIC_LETTER_CLASS = r"\u0621-\u063a\u0641-\u064a\u066e-\u066f\u0671-\u06d3\u06d5"
DIACRITIC_CLASS = r"\u064b-\u065f\u0670"

URDU_LETTERS = frozenset(
    "ءآأؤإئابتپٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۂھۃیےۓ"
    "كيىهۀة"
)

REGIONAL_NON_URDU_LETTERS = frozenset("ټډړږښڼېۍځڅٻڀڄڇڌڍڏڎڳڱڻڙۆۈۇۋڭ")

URDU_MARKERS = frozenset(
    {
        "کا",
        "کی",
        "کے",
        "میں",
        "ہے",
        "ہیں",
        "تھا",
        "تھی",
        "تھے",
        "اور",
        "کو",
        "سے",
        "پر",
        "نے",
        "یہ",
        "وہ",
        "کہ",
        "نہیں",
        "ہو",
        "کر",
        "بھی",
        "لیے",
        "گیا",
        "گئی",
        "گئے",
        "رہا",
        "رہی",
        "رہے",
        "جب",
        "تک",
        "اس",
        "ایک",
        "جو",
        "گا",
        "گی",
        "گے",
        "ہوتا",
        "ہوتی",
        "ہوتے",
        "کیا",
        "اپنے",
        "اپنی",
        "اپنا",
        "تو",
        "ہی",
        "بعد",
        "پہلے",
        "اب",
        "اگر",
        "لیکن",
        "مگر",
        "یا",
        "ان",
        "ہم",
        "تم",
        "آپ",
        "کوئی",
        "کچھ",
        "سب",
    }
)

REVERSED_URDU_WORDS = frozenset(
    {
        "ےہ",
        "ںیم",
        "روا",
        "ےک",
        "ےس",
        "وک",
        "ےن",
        "ںیہن",
        "ںیہ",
        "اھت",
        "یھت",
        "ےھت",
        "کئا",
        "یہب",
    }
)

ARABIC_PERSIAN_MARKERS = frozenset(
    {
        "فی",
        "علی",
        "الی",
        "ہذا",
        "ہذہ",
        "التی",
        "الذی",
        "الذین",
        "کانت",
        "ذلک",
        "تلک",
        "نحن",
        "سوف",
        "لقد",
        "است",
        "این",
        "آن",
        "شود",
        "بود",
        "برای",
        "می‌شود",
        "می‌کند",
        "می‌توان",
        "دارد",
        "دارند",
        "نیست",
        "ہستند",
        "بسیار",
        "زیرا",
        "گفتند",
    }
)

SHAHMUKHI_MARKERS = frozenset(
    {
        "وچ",
        "سی",
        "کیتا",
        "کیتی",
        "کیتے",
        "ایہہ",
        "اوہ",
        "وڈی",
        "وڈا",
        "وڈے",
        "مینوں",
        "تینوں",
        "تہاڈا",
        "ساڈا",
        "نال",
        "ہوندا",
        "ہوندی",
        "ہوندے",
        "جدوں",
        "اوہدے",
        "ایہدے",
        "جہنوں",
        "دے",
        "تے",
    }
)

STRIP_INVISIBLES_RE = re.compile(
    r"[\ufeff\u00ad\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
UNICODE_SPACES_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f\u3000\t]")
COLLAPSE_ZWNJ_RE = re.compile(r"\u200c{2,}")
STRAY_ZWNJ_RE = re.compile(
    rf"(?<![{PERSO_ARABIC_LETTER_CLASS}{DIACRITIC_CLASS}])\u200c"
    rf"|\u200c(?![{PERSO_ARABIC_LETTER_CLASS}])"
)
STACKED_DIACRITICS_RE = re.compile(rf"([{DIACRITIC_CLASS}]{{2}})[{DIACRITIC_CLASS}]+")
DIACRITICS_RE = re.compile(rf"[{DIACRITIC_CLASS}]")
URDU_QMARK_RE = re.compile(rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}])\?")
URDU_COMMA_BETWEEN_RE = re.compile(
    rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}])\s*,\s*(?=[{PERSO_ARABIC_LETTER_CLASS}])"
)
URDU_COMMA_TRAIL_RE = re.compile(rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}]),(?=\s|$)")
SPACE_BEFORE_PUNCT_RE = re.compile(r" +([۔،؟؛!])")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
MULTI_SPACE_RE = re.compile(r" {2,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[۔؟!])\s+")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CNIC_RE = re.compile(r"(?<!\d)(?:\d{5}-\d{7}-\d|[۰-۹]{5}-[۰-۹]{7}-[۰-۹])(?!\d)")
PK_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+92|0092|0)[\s-]?3\d{2}[\s-]?\d{7}(?!\d)"
)
INTL_PHONE_RE = re.compile(
    r"(?<!\w)\+\d{1,3}(?:[\s-]\d{2,4}){2,4}(?!\d)"
)
IPV4_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
)

BOILERPLATE_PATTERNS = (
    re.compile(r"^(?:مزید\s+پڑھیں|مزید\s+جانیں|یہ\s+بھی\s+پڑھیں|متعلقہ\s+خبریں)[:!۔\s]*$"),
    re.compile(r"^(?:شیئر\s+کریں|تبصرہ\s+کریں|سبسکرائب\s+کریں)[:!۔\s]*$"),
    re.compile(r"^(?:کاپی\s+رائٹ|تمام\s+حقوق\s+محفوظ\s+ہیں).*$"),
    re.compile(r"^(?:read\s+more|related\s+(?:posts|articles)|subscribe\s+now)[:!.\s]*$", re.I),
    re.compile(r"^(?:share\s+on\s+(?:facebook|twitter|x|whatsapp)).*$", re.I),
    re.compile(r"^(?:all\s+rights\s+reserved|cookie\s+policy|privacy\s+policy).*$", re.I),
)

DEDUP_STRIP_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
PII_PLACEHOLDERS_RE = re.compile(r"\[(?:EMAIL|PHONE|CNIC|IP)\]")


@dataclass
class AuditResult:
    normalized_text: str
    passed: bool
    rejection_reasons: list[str]
    script_purity: float
    non_urdu_regional_ratio: float
    urdu_marker_hits: int
    arabic_persian_marker_hits: int
    repeated_line_ratio: float
    pii_redacted_count: int
    char_count: int
    word_count: int
    dedup_hash: str


def decompose_presentation_forms(text: str) -> str:
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp == 0xFDF2:
            out.append("اللہ")
        elif (0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFC) and cp not in (
            0xFDFA,
            0xFDFB,
        ):
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def strip_diacritics(text: str) -> str:
    return DIACRITICS_RE.sub("", text)


def normalize_urdu_text(text: str, preserve_diacritics: bool = True) -> str:
    if not text:
        return ""

    text = decompose_presentation_forms(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = STRIP_INVISIBLES_RE.sub("", text)
    text = UNICODE_SPACES_RE.sub(" ", text)

    text = text.translate(URDU_CHAR_MAP)

    text = text.replace("\u06c1\u0654", "\u06c2")
    text = text.replace("\u06d2\u0654", "\u06d3")

    text = COLLAPSE_ZWNJ_RE.sub("\u200c", text)
    text = STRAY_ZWNJ_RE.sub("", text)

    if preserve_diacritics:
        text = STACKED_DIACRITICS_RE.sub(r"\1", text)
    else:
        text = strip_diacritics(text)

    text = URDU_QMARK_RE.sub("؟", text)
    text = URDU_COMMA_BETWEEN_RE.sub("، ", text)
    text = URDU_COMMA_TRAIL_RE.sub("،", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)

    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    return cleaned


def strip_boilerplate_lines(text: str) -> str:
    if not text:
        return ""
    kept: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and len(stripped) < 80 and any(
            pat.match(stripped) for pat in BOILERPLATE_PATTERNS
        ):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    return MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def redact_pii(text: str) -> tuple[str, int]:
    total = 0
    for pattern, repl in (
        (EMAIL_RE, "[EMAIL]"),
        (CNIC_RE, "[CNIC]"),
        (PK_PHONE_RE, "[PHONE]"),
        (INTL_PHONE_RE, "[PHONE]"),
        (IPV4_RE, "[IP]"),
    ):
        text, n = pattern.subn(repl, text)
        total += n
    return text, total


def compute_dedup_hash(text: str) -> str:
    key = strip_diacritics(text)
    key = DEDUP_STRIP_PUNCT_RE.sub(" ", key)
    key = re.sub(r"\s+", " ", key).strip()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def is_ocr_garbled(text: str) -> bool:
    if not text:
        return False
    if "\ufffd" in text:
        return True
    clean_words = [
        DEDUP_STRIP_PUNCT_RE.sub("", strip_diacritics(w))
        for w in text.split()
    ]
    clean_words = [w for w in clean_words if w]
    if sum(1 for w in clean_words if w in REVERSED_URDU_WORDS) >= 3:
        return True
    n_words = len(clean_words)
    if n_words < 20:
        return False
    single_letter_tokens = 0
    short_1_2 = 0
    total_len = 0
    for word in clean_words:
        lw = len(word)
        total_len += lw
        if lw <= 2:
            short_1_2 += 1
            if lw == 1 and "\u0600" <= word <= "\u06ff":
                single_letter_tokens += 1
    mean_len = total_len / n_words
    return (
        (single_letter_tokens / n_words) > 0.18
        or (n_words >= 30 and mean_len < 2.6)
        or (n_words >= 30 and (short_1_2 / n_words) > 0.65)
    )


def chunk_classical_text(
    text: str,
    title: str = "",
    target_chars: int = 1800,
    min_chunk_chars: int = 200,
) -> list[str]:
    if not text:
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    segments: list[str] = []
    for para in paragraphs:
        if len(para) <= target_chars:
            segments.append(para)
            continue
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        buf = ""
        for sent in sentences:
            if not buf:
                buf = sent
            elif len(buf) + 1 + len(sent) <= target_chars:
                buf = f"{buf} {sent}"
            else:
                segments.append(buf)
                buf = sent
        if buf:
            segments.append(buf)

    chunks: list[str] = []
    current = ""
    for seg in segments:
        if not current:
            current = seg
        elif len(current) + 2 + len(seg) <= target_chars:
            current = f"{current}\n\n{seg}"
        else:
            chunks.append(current)
            current = seg
    if current:
        chunks.append(current)

    clean_title = title.strip()
    if chunks and clean_title and not chunks[0].startswith(clean_title):
        chunks[0] = f"{clean_title}\n\n{chunks[0]}"

    return [c.strip() for c in chunks if len(c.strip()) >= min_chunk_chars]


LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
SEPARATOR_LINE_RE = re.compile(r"^[\s*\-_=~•·.]+$")


def clean_poetry_text(text: str) -> str:
    if not text:
        return ""
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if SEPARATOR_LINE_RE.match(line):
            continue
        latin_count = len(LATIN_LETTER_RE.findall(line))
        urdu_count = sum(1 for ch in line if ch in URDU_LETTERS)
        if latin_count >= 4 and urdu_count < 3:
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def compute_metrics(text: str) -> dict[str, Any]:
    text_for_purity = PII_PLACEHOLDERS_RE.sub("", text)
    alpha_chars = [ch for ch in text_for_purity if ch.isalpha()]
    urdu_count = sum(1 for ch in alpha_chars if ch in URDU_LETTERS)
    script_purity = (urdu_count / len(alpha_chars)) if alpha_chars else 0.0

    perso_arabic_count = sum(
        1 for ch in alpha_chars if "\u0600" <= ch <= "\u06ff"
    )
    regional_count = sum(1 for ch in alpha_chars if ch in REGIONAL_NON_URDU_LETTERS)
    non_urdu_regional_ratio = (
        (regional_count / perso_arabic_count) if perso_arabic_count else 0.0
    )

    tokens = [
        DEDUP_STRIP_PUNCT_RE.sub("", strip_diacritics(tok))
        for tok in text.split()
    ]
    tokens = [tok for tok in tokens if tok]
    urdu_marker_hits = sum(1 for tok in tokens if tok in URDU_MARKERS)
    arabic_persian_marker_hits = sum(
        1 for tok in tokens if tok in ARABIC_PERSIAN_MARKERS
    )
    shahmukhi_marker_hits = sum(1 for tok in tokens if tok in SHAHMUKHI_MARKERS)

    non_empty_lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(non_empty_lines) >= 3:
        repeated_line_ratio = (
            len(non_empty_lines) - len(set(non_empty_lines))
        ) / len(non_empty_lines)
    else:
        repeated_line_ratio = 0.0

    return {
        "script_purity": round(script_purity, 4),
        "non_urdu_regional_ratio": round(non_urdu_regional_ratio, 4),
        "urdu_marker_hits": urdu_marker_hits,
        "arabic_persian_marker_hits": arabic_persian_marker_hits,
        "shahmukhi_marker_hits": shahmukhi_marker_hits,
        "repeated_line_ratio": round(repeated_line_ratio, 4),
        "char_count": len(text),
        "word_count": len(text.split()),
    }


def analyze_document(
    raw_text: str,
    tier: str = "web_refined",
    min_chars: int = 150,
    strip_boilerplate: bool = True,
    apply_pii_redaction: bool = True,
) -> AuditResult:
    normalized = normalize_urdu_text(raw_text, preserve_diacritics=True)

    if strip_boilerplate:
        normalized = strip_boilerplate_lines(normalized)

    pii_count = 0
    if apply_pii_redaction:
        normalized, pii_count = redact_pii(normalized)

    metrics = compute_metrics(normalized)
    dedup_hash = compute_dedup_hash(normalized)

    reasons: list[str] = []
    purity_threshold = 0.92 if tier == "heritage" else 0.80

    if metrics["char_count"] < min_chars:
        reasons.append(f"below_min_chars({metrics['char_count']}<{min_chars})")
    if metrics["script_purity"] < purity_threshold:
        reasons.append(
            f"low_script_purity({metrics['script_purity']:.2f}<{purity_threshold:.2f})"
        )
    if metrics["non_urdu_regional_ratio"] > 0.05:
        reasons.append(
            f"regional_script_leakage({metrics['non_urdu_regional_ratio']:.2f}>0.05)"
        )
    if metrics["repeated_line_ratio"] > 0.30:
        reasons.append(
            f"high_line_repetition({metrics['repeated_line_ratio']:.2f}>0.30)"
        )
    if is_ocr_garbled(normalized):
        reasons.append("ocr_garble_detected")
    if (
        (metrics["word_count"] >= 20 and metrics["urdu_marker_hits"] == 0)
        or (
            metrics["word_count"] >= 30
            and (metrics["urdu_marker_hits"] / metrics["word_count"]) < 0.08
        )
        or (
            metrics["arabic_persian_marker_hits"] >= 3
            and metrics["arabic_persian_marker_hits"] > metrics["urdu_marker_hits"] * 2
        )
        or (
            metrics["shahmukhi_marker_hits"] >= 3
            and metrics["shahmukhi_marker_hits"] >= metrics["urdu_marker_hits"]
        )
    ):
        reasons.append("non_urdu_language_suspected")

    return AuditResult(
        normalized_text=normalized,
        passed=(len(reasons) == 0),
        rejection_reasons=reasons,
        script_purity=metrics["script_purity"],
        non_urdu_regional_ratio=metrics["non_urdu_regional_ratio"],
        urdu_marker_hits=metrics["urdu_marker_hits"],
        arabic_persian_marker_hits=metrics["arabic_persian_marker_hits"],
        repeated_line_ratio=metrics["repeated_line_ratio"],
        pii_redacted_count=pii_count,
        char_count=metrics["char_count"],
        word_count=metrics["word_count"],
        dedup_hash=dedup_hash,
    )


def build_ganjina_record(
    result: AuditResult,
    tier: str,
    register: str,
    domain: str,
    era: str,
    source: str,
    license_name: str,
    is_permissive: bool,
    quality_score: int = -1,
    ingested_at: str | None = None,
) -> dict[str, Any]:
    if ingested_at is None:
        ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    doc_id = f"ganjina-{tier}-{result.dedup_hash[:16]}"
    return {
        "id": doc_id,
        "text": result.normalized_text,
        "tier": tier,
        "register": register,
        "domain": domain,
        "era": era,
        "source": source,
        "license": license_name,
        "is_permissive": bool(is_permissive),
        "script_purity": float(result.script_purity),
        "quality_score": int(quality_score),
        "char_count": int(result.char_count),
        "word_count": int(result.word_count),
        "dedup_hash": result.dedup_hash,
        "standard_version": STANDARD_VERSION,
        "ingested_at": ingested_at,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit sample Urdu documents using Ganjina Standard v3.0."
    )
    parser.add_argument(
        "--audit-file",
        type=Path,
        default=Path("Context/Samples/audit-samples.json"),
        help="Path to JSON list of sample documents.",
    )
    args = parser.parse_args()

    samples = json.loads(args.audit_file.read_text(encoding="utf-8"))
    passed_count = 0
    for item in samples:
        tier = item.get("tier", "web_refined")
        min_chars = item.get("min_chars", 150)
        res = analyze_document(item["text"], tier=tier, min_chars=min_chars)
        if res.passed:
            passed_count += 1
        summary = asdict(res)
        summary["sample_id"] = item.get("id", "unknown")
        summary["preview"] = res.normalized_text[:100]
        del summary["normalized_text"]
        print(json.dumps(summary, ensure_ascii=False))

    print(
        f"\nAudit complete: {passed_count}/{len(samples)} passed "
        f"(standard v{STANDARD_VERSION})."
    )


if __name__ == "__main__":
    main()
