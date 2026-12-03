"""Unit tests for Ganjina Tier 1 and Tier 2 curation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PIPELINES_DIR = Path(__file__).resolve().parent
IDIOMS_PATH = PIPELINES_DIR.parent / "Samples" / "tier1_urdu_idioms_seed.json"

if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from curate_tier1_tier2 import (  # noqa: E402
    clean_wiki_text,
    curate_records,
    is_wiki_stub,
)


class TestCurateTier1Tier2(unittest.TestCase):
    def test_clean_wiki_text_strips_sections_namespaces_and_citations(self) -> None:
        raw = (
            "لاہور پاکستان کا دوسرا بڑا شہر ہے[1]۔ اس کی تاریخ صدیوں پرانی ہے[حوالہ درکار]۔\n"
            "فائل:Lahore_gate.jpg\n"
            "زمرہ:پاکستان کے شہر\n"
            "== حوالہ جات ==\n"
            "1. تاریخ لاہور\n"
            "== بیرونی روابط ==\n"
            "https://example.org"
        )
        cleaned = clean_wiki_text(raw)
        self.assertIn("لاہور پاکستان کا دوسرا بڑا شہر ہے۔", cleaned)
        self.assertIn("اس کی تاریخ صدیوں پرانی ہے۔", cleaned)
        self.assertNotIn("[1]", cleaned)
        self.assertNotIn("[حوالہ درکار]", cleaned)
        self.assertNotIn("زمرہ:", cleaned)
        self.assertNotIn("فائل:", cleaned)
        self.assertNotIn("حوالہ جات", cleaned)
        self.assertNotIn("تاریخ لاہور", cleaned)

    def test_is_wiki_stub_detection(self) -> None:
        bot_stub = (
            "چک نمبر 120 پنجاب، پاکستان کے ضلع سرگودھا میں ایک گاؤں ہے جو تحصیل بھلوال میں واقع ہے۔ "
            "اس کی آبادی چند سو افراد پر مشتمل ہے اور یہ زرعی علاقے میں آتا ہے۔"
        )
        self.assertTrue(is_wiki_stub(bot_stub, min_chars=250))

        substantive = (
            "علامہ محمد اقبال بیسویں صدی کے معروف شاعر، فلسفی اور مفکر تھے۔ "
            "ان کی شاعری نے برصغیر کے مسلمانوں میں بیداری، خودی اور عمل کا نیا شعور پیدا کیا۔ "
            "انہوں نے اردو اور فارسی دونوں زبانوں میں عظیم ادبی سرمایہ چھوڑا جن میں بانگ درا، "
            "بال جبریل، ضرب کلیم اور اسرار خودی شامل ہیں۔ ان کے افکار آج بھی علمی و ادبی حلقوں میں "
            "گہری توجہ سے پڑھے اور سمجھائے جاتے ہیں۔"
        )
        self.assertFalse(is_wiki_stub(substantive, min_chars=250))

    def test_tier1_idioms_seed_curation_and_deduplication(self) -> None:
        items = json.loads(IDIOMS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(items), 50)

        # Inject an exact duplicate of item[0] to verify deduplication
        with_dup = list(items) + [dict(items[0])]
        records, summary = curate_records(
            raw_items=with_dup,
            source_name="tier1_urdu_idioms_seed",
            default_tier="heritage",
            default_register="idiom",
            default_domain="culture",
            default_era="classical",
            default_license="CC0-1.0",
            default_is_permissive=True,
            is_wiki=False,
        )

        self.assertEqual(summary.total_seen, 51)
        self.assertEqual(summary.total_passed, 50)
        self.assertEqual(summary.duplicates_dropped, 1)
        self.assertEqual(summary.total_rejected, 0)
        self.assertEqual(summary.mean_script_purity, 1.0)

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
        for rec in records:
            self.assertEqual(set(rec.keys()), expected_keys)
            self.assertTrue(rec["is_permissive"])
            self.assertEqual(rec["tier"], "heritage")
            self.assertEqual(rec["script_purity"], 1.0)
            self.assertGreaterEqual(rec["char_count"], 150)

    def test_extract_text_and_title_flexible_columns(self) -> None:
        poetry_rows = [
            {
                "Title": "غزل",
                "Content": (
                    "دلِ ناداں تجھے ہوا کیا ہے\n"
                    "آخر اس درد کی دوا کیا ہے\n"
                    "ہم ہیں مشتاق اور وہ بیزار\n"
                    "یا الٰہی یہ ماجرا کیا ہے"
                ),
            }
        ]
        records, summary = curate_records(
            raw_items=poetry_rows,
            source_name="urdu_poetry",
            default_tier="heritage",
            default_register="poetry",
            default_domain="literature",
            default_era="classical",
            default_license="unknown-open-hf",
            default_is_permissive=False,
            is_wiki=False,
            min_chars=80,
        )
        self.assertEqual(summary.total_passed, 1)
        self.assertTrue(records[0]["text"].startswith("غزل"))


if __name__ == "__main__":
    unittest.main()
