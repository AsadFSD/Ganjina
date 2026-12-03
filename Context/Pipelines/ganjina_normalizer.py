"""Ganjina Urdu Text Normalization, Purity Filtering, PII Redaction, and Schema Builder.

Implements Ganjina Urdu Standard v1.0.0 using Python standard library only.
"""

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

STANDARD_VERSION = "1.0.0"

# Canonical Urdu character translation map (Arabic/Persian codepoints -> Urdu Nastaliq)
# Strictly preserves Bari Yeh (U+06D2) and Do-Chashmee Heh (U+06BE).
URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",  # Arabic Kaf -> Urdu Keheh
        "\u06aa": "\u06a9",  # Swash Kaf -> Urdu Keheh
        "\u064a": "\u06cc",  # Arabic Yeh -> Urdu Yeh
        "\u0649": "\u06cc",  # Alef Maksura -> Urdu Yeh
        "\u0647": "\u06c1",  # Arabic Heh -> Urdu Gol Heh
        "\u06d5": "\u06c1",  # Kurdish/Ae Heh -> Urdu Gol Heh
        "\u06c0": "\u06c2",  # Heh w/ Yeh above -> Urdu Heh Goal w/ Hamza
        "\u0629": "\u06c3",  # Teh Marbuta -> Urdu Teh Marbuta Goal
        # Arabic-Indic digits -> Extended Urdu/Eastern Arabic-Indic digits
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

# Perso-Arabic letters (excluding punctuation like U+06D4, U+060C, U+061F, U+061B)
PERSO_ARABIC_LETTER_CLASS = r"\u0621-\u063a\u0641-\u064a\u066e-\u066f\u0671-\u06d3\u06d5"
DIACRITIC_CLASS = r"\u064b-\u065f\u0670"

# Urdu script letters for script purity computation
URDU_LETTERS = frozenset(
    "ءآأؤإئابتپٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۂھۃیےۓ"
    "كيىهۀة"
)

# Regional letters (Pashto / Sindhi) that should be rare in pure Urdu documents
REGIONAL_NON_URDU_LETTERS = frozenset("ټډړږښڼېۍځڅٻڀڄڇڌڍڏڎڳڱڻڙ")

# High-frequency Urdu function words (after canonicalization)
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
    }
)

# Unambiguously Arabic or Persian function words (after canonicalization)
ARABIC_PERSIAN_MARKERS = frozenset(
    {
        # Arabic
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
        # Persian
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

# Compiled regex patterns
_RE_STRIP_INVISIBLES = re.compile(
    r"[\ufeff\u00ad\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
_RE_UNICODE_SPACES = re.compile(r"[\u00a0\u2000-\u200a\u202f\u3000\t]")
_RE_COLLAPSE_ZWNJ = re.compile(r"\u200c{2,}")
_RE_STRAY_ZWNJ = re.compile(
    rf"(?<![{PERSO_ARABIC_LETTER_CLASS}{DIACRITIC_CLASS}])\u200c"
    rf"|\u200c(?![{PERSO_ARABIC_LETTER_CLASS}])"
)
_RE_STACKED_DIACRITICS = re.compile(rf"([{DIACRITIC_CLASS}]{{2}})[{DIACRITIC_CLASS}]+")
_RE_DIACRITICS = re.compile(rf"[{DIACRITIC_CLASS}]")
_RE_URDU_QMARK = re.compile(rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}])\?")
_RE_URDU_COMMA_BETWEEN = re.compile(
    rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}])\s*,\s*(?=[{PERSO_ARABIC_LETTER_CLASS}])"
)
_RE_URDU_COMMA_TRAIL = re.compile(rf"(?<=[{PERSO_ARABIC_LETTER_CLASS}]),(?=\s|$)")
_RE_SPACE_BEFORE_PUNCT = re.compile(r" +([۔،؟؛!])")
_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
_RE_MULTI_SPACE = re.compile(r" {2,}")

# PII patterns
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_CNIC = re.compile(r"(?<!\d)(?:\d{5}-\d{7}-\d|[۰-۹]{5}-[۰-۹]{7}-[۰-۹])(?!\d)")
_RE_PK_PHONE = re.compile(
    r"(?<!\d)(?:\+92|0092|0)[\s-]?3\d{2}[\s-]?\d{7}(?!\d)"
)
_RE_INTL_PHONE = re.compile(
    r"(?<!\w)\+\d{1,3}(?:[\s-]\d{2,4}){2,4}(?!\d)"
)
_RE_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
)

# Short standalone web boilerplate lines
_BOILERPLATE_PATTERNS = (
    re.compile(r"^(?:مزید\s+پڑھیں|مزید\s+جانیں|یہ\s+بھی\s+پڑھیں|متعلقہ\s+خبریں)[:!۔\s]*$"),
    re.compile(r"^(?:شیئر\s+کریں|تبصرہ\s+کریں|سبسکرائب\s+کریں)[:!۔\s]*$"),
    re.compile(r"^(?:کاپی\s+رائٹ|تمام\s+حقوق\s+محفوظ\s+ہیں).*$"),
    re.compile(r"^(?:read\s+more|related\s+(?:posts|articles)|subscribe\s+now)[:!.\s]*$", re.I),
    re.compile(r"^(?:share\s+on\s+(?:facebook|twitter|x|whatsapp)).*$", re.I),
    re.compile(r"^(?:all\s+rights\s+reserved|cookie\s+policy|privacy\s+policy).*$", re.I),
)

_RE_DEDUP_STRIP_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_RE_PII_PLACEHOLDERS = re.compile(r"\[(?:EMAIL|PHONE|CNIC|IP)\]")


@dataclass
class AuditResult:
    """Result of normalizing and auditing a single Urdu document."""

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


def _decompose_presentation_forms(text: str) -> str:
    """Selectively decompose Arabic Presentation Forms without altering normal Urdu letters."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp == 0xFDF2:  # Allah ligature
            out.append("اللہ")
        elif (0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFC) and cp not in (
            0xFDFA,  # Honorific ligature (sallallahu alayhi wa sallam)
            0xFDFB,  # Honorific ligature (jalla jalaluhu)
        ):
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def strip_diacritics(text: str) -> str:
    """Remove Urdu/Arabic combining diacritics (aerab) from text."""
    return _RE_DIACRITICS.sub("", text)


def normalize_urdu_text(text: str, preserve_diacritics: bool = True) -> str:
    """Apply Ganjina Urdu Standard v1.0 canonicalization and hygiene rules."""
    if not text:
        return ""

    text = _decompose_presentation_forms(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove invisible noise and normalize whitespace
    text = _RE_STRIP_INVISIBLES.sub("", text)
    text = _RE_UNICODE_SPACES.sub(" ", text)

    # Canonicalize Arabic/Persian codepoints and digits to Urdu
    text = text.translate(URDU_CHAR_MAP)

    # Combine decomposed hamza forms after base canonicalization
    text = text.replace("\u06c1\u0654", "\u06c2")  # Heh with hamza above
    text = text.replace("\u06d2\u0654", "\u06d3")  # Bari Yeh with hamza above

    # Clean ZWNJ: collapse runs, keep only between Perso-Arabic letters
    text = _RE_COLLAPSE_ZWNJ.sub("\u200c", text)
    text = _RE_STRAY_ZWNJ.sub("", text)

    # Diacritics handling
    if preserve_diacritics:
        text = _RE_STACKED_DIACRITICS.sub(r"\1", text)
    else:
        text = strip_diacritics(text)

    # Punctuation normalization for Urdu prose
    text = _RE_URDU_QMARK.sub("؟", text)
    text = _RE_URDU_COMMA_BETWEEN.sub("، ", text)
    text = _RE_URDU_COMMA_TRAIL.sub("،", text)
    text = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", text)

    # Collapse spaces per line and cap consecutive blank lines
    lines = [_RE_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _RE_MULTI_NEWLINE.sub("\n\n", cleaned).strip()
    return cleaned


def strip_boilerplate_lines(text: str) -> str:
    """Remove short standalone web boilerplate lines."""
    if not text:
        return ""
    kept: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and len(stripped) < 80 and any(
            pat.match(stripped) for pat in _BOILERPLATE_PATTERNS
        ):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    return _RE_MULTI_NEWLINE.sub("\n\n", cleaned).strip()


def redact_pii(text: str) -> tuple[str, int]:
    """Redact emails, CNICs, phone numbers, and IPv4 addresses. Returns (text, count)."""
    total = 0
    for pattern, repl in (
        (_RE_EMAIL, "[EMAIL]"),
        (_RE_CNIC, "[CNIC]"),
        (_RE_PK_PHONE, "[PHONE]"),
        (_RE_INTL_PHONE, "[PHONE]"),
        (_RE_IPV4, "[IP]"),
    ):
        text, n = pattern.subn(repl, text)
        total += n
    return text, total


def compute_dedup_hash(text: str) -> str:
    """Compute SHA-256 hash on diacritic-stripped, punctuation-stripped canonical key."""
    key = strip_diacritics(text)
    key = _RE_DEDUP_STRIP_PUNCT.sub(" ", key)
    key = re.sub(r"\s+", " ", key).strip()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _compute_metrics(text: str) -> dict[str, Any]:
    """Compute script purity, regional ratio, language marker counts, and line repetition."""
    text_for_purity = _RE_PII_PLACEHOLDERS.sub("", text)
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
        _RE_DEDUP_STRIP_PUNCT.sub("", strip_diacritics(tok))
        for tok in text.split()
    ]
    tokens = [tok for tok in tokens if tok]
    urdu_marker_hits = sum(1 for tok in tokens if tok in URDU_MARKERS)
    arabic_persian_marker_hits = sum(
        1 for tok in tokens if tok in ARABIC_PERSIAN_MARKERS
    )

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
    """Normalize, clean, and audit a document against Ganjina Standard v1.0 thresholds."""
    preserve_diacritics = True
    normalized = normalize_urdu_text(raw_text, preserve_diacritics=preserve_diacritics)

    if strip_boilerplate:
        normalized = strip_boilerplate_lines(normalized)

    pii_count = 0
    if apply_pii_redaction:
        normalized, pii_count = redact_pii(normalized)

    metrics = _compute_metrics(normalized)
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
    if (
        metrics["word_count"] >= 20 and metrics["urdu_marker_hits"] == 0
    ) or (
        metrics["arabic_persian_marker_hits"] >= 3
        and metrics["arabic_persian_marker_hits"] > metrics["urdu_marker_hits"] * 2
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
    """Build a 16-column dictionary matching the Ganjina v1.0 Parquet schema."""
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


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Audit sample Urdu documents using Ganjina Standard v1.0."
    )
    parser.add_argument(
        "--audit-file",
        type=Path,
        required=True,
        help="Path to JSON list of sample documents ({id, tier, text, ...}).",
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
    _run_cli()
