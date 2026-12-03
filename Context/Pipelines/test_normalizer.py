"""Unit tests for Ganjina Standard v1.0 Urdu normalizer and audit pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PIPELINES_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = PIPELINES_DIR.parent / "Samples" / "normalizer_audit_samples.json"

if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from ganjina_normalizer import (  # noqa: E402
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    compute_dedup_hash,
    normalize_urdu_text,
    redact_pii,
    strip_boilerplate_lines,
    strip_diacritics,
)


class TestGanjinaNormalizer(unittest.TestCase):
    def test_canonical_urdu_mapping_and_preservation(self) -> None:
        raw = "\ufeffكلامِ پاك يہ هے كہ بھائي اور لڑكے گھر آئيں۔"
        norm = normalize_urdu_text(raw)
        # Arabic Kaf/Yeh/Heh mapped to Urdu Keheh/Yeh/Gol Heh
        self.assertNotIn("\u0643", norm)
        self.assertNotIn("\u064a", norm)
        self.assertNotIn("\u0647", norm)
        self.assertNotIn("\ufeff", norm)
        self.assertIn("کلامِ پاک", norm)
        self.assertIn("یہ ہے کہ", norm)
        # Aspirated Do-Chashmee Heh and Bari Yeh must stay preserved
        self.assertIn("بھائی", norm)
        self.assertIn("لڑکے", norm)
        self.assertIn("گھر", norm)

    def test_do_chashmee_heh_never_collapsed(self) -> None:
        words = "بھائی پھول تھوڑا ٹھیک جھنڈا چھتری دھوپ ڈھول کھانا گھر"
        norm = normalize_urdu_text(words)
        self.assertEqual(norm, words)
        self.assertEqual(norm.count("\u06be"), 10)

    def test_zwnj_and_invisible_hygiene(self) -> None:
        raw = "\u200e\u200cخوب\u200c\u200cصورت\u200d اور\u00ad می\u200cں\u200c ۔"
        norm = normalize_urdu_text(raw)
        self.assertIn("خوب\u200cصورت", norm)
        self.assertIn("می\u200cں", norm)
        self.assertFalse(norm.startswith("\u200c"))
        self.assertNotIn("\u200d", norm)
        self.assertNotIn("\u200e", norm)
        self.assertNotIn("\u00ad", norm)
        self.assertNotIn(" \u06d4", norm)

    def test_presentation_forms_and_diacritic_dedup_hash(self) -> None:
        vocalized = "بِسْمِ ﷲِ الرَّحْمٰنِ الرَّحِیْمِ۔ عِلْم و اَدَب ﮎِی دُنیا مِیْں ﯼہ سَب ہَیں۔"
        unvocalized = "بسم اللہ الرحمن الرحیم۔ علم و ادب کی دنیا میں یہ سب ہیں۔"
        norm_voc = normalize_urdu_text(vocalized, preserve_diacritics=True)
        norm_unvoc = normalize_urdu_text(unvocalized, preserve_diacritics=True)

        self.assertIn("اللہ", norm_voc)
        self.assertIn("کِی", norm_voc)
        self.assertIn("یہ", norm_voc)
        # Authentic diacritics preserved in heritage text
        self.assertNotEqual(norm_voc, strip_diacritics(norm_voc))
        # Dedup hashes must match across vocalized and unvocalized copies
        self.assertEqual(compute_dedup_hash(norm_voc), compute_dedup_hash(norm_unvoc))

    def test_pii_redaction_preserves_dates_and_years(self) -> None:
        raw = (
            "ای میل user@example.com اور فون 0300-1234567 یا +92 321 7654321، "
            "شناختی کارڈ 35202-1234567-1 اور آئی پی 203.0.113.5 ہے جبکہ 1947 اور 2026-12-03 تاریخیں ہیں۔"
        )
        redacted, count = redact_pii(raw)
        self.assertEqual(count, 5)
        self.assertIn("[EMAIL]", redacted)
        self.assertIn("[PHONE]", redacted)
        self.assertIn("[CNIC]", redacted)
        self.assertIn("[IP]", redacted)
        self.assertIn("1947", redacted)
        self.assertIn("2026-12-03", redacted)
        self.assertNotIn("user@example.com", redacted)
        self.assertNotIn("35202-1234567-1", redacted)

    def test_boilerplate_stripping(self) -> None:
        raw = "Read more\nیہ اصل مضمون کی عبارت ہے۔\nمزید پڑھیں\nتمام حقوق محفوظ ہیں"
        cleaned = strip_boilerplate_lines(raw)
        self.assertEqual(cleaned, "یہ اصل مضمون کی عبارت ہے۔")

    def test_all_audit_samples_match_expectations(self) -> None:
        samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(samples), 10)
        for item in samples:
            res = analyze_document(item["text"], tier=item["tier"])
            self.assertEqual(
                res.passed,
                item["expected_pass"],
                f"Sample {item['id']} mismatch: reasons={res.rejection_reasons}",
            )
            if item["expected_pass"]:
                self.assertEqual(
                    res.script_purity,
                    1.0,
                    f"Expected pure Urdu sample {item['id']} to have script_purity=1.0, got {res.script_purity}",
                )

    def test_parquet_schema_record_builder(self) -> None:
        samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        first = samples[0]
        res = analyze_document(first["text"], tier=first["tier"])
        rec = build_ganjina_record(
            result=res,
            tier="knowledge",
            register="educational",
            domain="literature",
            era="modern",
            source="audit_sample",
            license_name="CC0-1.0",
            is_permissive=True,
            quality_score=4,
            ingested_at="2026-12-03",
        )
        expected_keys = {
            "id",
            "text",
            "tier",
            "register",
            "domain",
            "era",
            "source",
            "license",
            "is_permissive",
            "script_purity",
            "quality_score",
            "char_count",
            "word_count",
            "dedup_hash",
            "standard_version",
            "ingested_at",
        }
        self.assertEqual(set(rec.keys()), expected_keys)
        self.assertEqual(rec["standard_version"], STANDARD_VERSION)
        self.assertTrue(rec["id"].startswith("ganjina-knowledge-"))
        self.assertTrue(rec["is_permissive"])


if __name__ == "__main__":
    unittest.main()
