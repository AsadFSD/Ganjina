"""Unit tests for Ganjina Phase 4 (Tier 3) and Phase 5 (Dataset Card Publisher)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PIPELINES_DIR = Path(__file__).resolve().parent
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from benchmark_tokenizer_and_audit import compute_normalization_impact  # noqa: E402
from curate_tier3_web import curate_tier3_stream, score_urdu_quality  # noqa: E402
from ganjina_normalizer import analyze_document  # noqa: E402
from publish_dataset_card import compute_size_category, render_dataset_card  # noqa: E402


class TestTier3AndCard(unittest.TestCase):
    def test_score_urdu_quality_tiers(self) -> None:
        # Low-quality repetitive / fragmented text
        low = "یہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ"
        self.assertLessEqual(score_urdu_quality(low, 1.0, 8), 1)

        # High-quality multi-paragraph educational prose
        rich = (
            "اردو ادب اور لسانیات کی تاریخ میں انیسویں صدی کو ایک بنیادی سنگ میل کی حیثیت حاصل ہے۔ "
            "اس عہد میں نثر نگاری نے سادگی، روانی اور فکری گہرائی اختیار کی جس سے علمی، تاریخی اور "
            "سائنسی موضوعات کو عام قاری تک پہنچانا ممکن ہوا۔ سرسید احمد خان، حالی، شبلی نعمانی اور "
            "نذیر احمد جیسے مصنفین نے زبان کو جدید تقاضوں سے ہم آہنگ کرنے میں غیر معمولی کردار ادا کیا۔ "
            "ان تحریروں میں استدلال کی قوت اور بیان کی وضاحت نمایاں طور پر محسوس کی جا سکتی ہے۔\n\n"
            "بیسویں صدی کے آغاز میں افسانہ، تنقید اور صحافت کے نئے اسالیب سامنے آئے جنہوں نے اردو نثر کو "
            "مزید وسعت بخشی۔ تعلیمی اداروں، جامعات اور تحقیقی مراکز میں لکھی جانے والی کتب نے سائنسی "
            "اصطلاحات اور سماجی علوم کے لیے ایک مضبوط بنیاد فراہم کی۔ آج کے ڈیجیٹل دور میں اس علمی ذخیرے "
            "کی حفاظت اور معیاری ڈیجیٹل اشاعت نہایت اہمیت رکھتی ہے تاکہ آنے والی نسلیں اور جدید نظام "
            "اس مستند زبان سے بھرپور استفادہ کر سکیں۔"
        )
        score = score_urdu_quality(rich, 1.0, 35)
        self.assertGreaterEqual(score, 4)

    def test_curate_tier3_stream_exact_and_prefix_dedup(self) -> None:
        base_prefix = (
            "پاکستان میں جدید زراعت کے فروغ کے لیے نئے آبپاشی نظام اور بہتر بیجوں کا استعمال تیزی سے "
            "بڑھ رہا ہے جس سے کسانوں کی پیداوار میں نمایاں اضافہ ہو رہا ہے۔ ماہرین کا کہنا ہے کہ موسمیاتی "
            "تبدیلیوں کے پیش نظر محفوظ طریقے اپنانا وقت کی اہم ضرورت ہے۔ "
        )
        doc1 = base_prefix + "اس حوالے سے مختلف تحقیقی ادارے کسانوں کو عملی تربیت بھی فراہم کر رہے ہیں۔"
        # Same first 200+ chars, slightly different ending -> should drop as near-duplicate
        doc_near_dup = base_prefix + "مقامی منڈیوں میں اس کے مثبت اثرات جلد نظر آنا شروع ہو جائیں گے۔"
        doc_distinct = (
            "سائنس اور ٹیکنالوجی کے میدان میں مصنوعی ذہانت نے تعلیمی وسائل، ترجمے اور تحقیق کے نئے دروازے "
            "کھول دیے ہیں۔ علاقائی اور قومی زبانوں کے لیے معیاری لسانی ڈیٹا کی تیاری اس بات کو یقینی بناتی ہے "
            "کہ ڈیجیٹل ٹولز مقامی ثقافت اور درست قواعد کے مطابق کام کر سکیں۔"
        )

        items = [
            {"text": doc1},
            {"text": doc1},  # exact duplicate
            {"text": doc_near_dup},  # near-duplicate mirror
            {"text": doc_distinct},
        ]
        records, summary = curate_tier3_stream(
            raw_items=items,
            output_dir=PIPELINES_DIR,
            dry_run=True,
            max_docs=100,
        )

        self.assertEqual(summary.total_seen, 4)
        self.assertEqual(summary.total_passed, 2)
        self.assertEqual(summary.exact_duplicates_dropped, 1)
        self.assertEqual(summary.near_duplicates_dropped, 1)
        self.assertEqual(len(records), 2)
        for rec in records:
            self.assertEqual(rec["tier"], "web_refined")
            self.assertGreaterEqual(rec["quality_score"], 2)

    def test_render_dataset_card_contains_configs_stats_and_bibtex(self) -> None:
        stats = {
            "tiers": {
                "heritage": {
                    "docs": 200,
                    "words": 15000,
                    "chars": 75000,
                    "permissive_docs": 20,
                    "mean_script_purity": 0.995,
                },
                "knowledge": {
                    "docs": 50000,
                    "words": 12000000,
                    "chars": 60000000,
                    "permissive_docs": 0,
                    "mean_script_purity": 0.971,
                },
                "web_refined": {
                    "docs": 100000,
                    "words": 35000000,
                    "chars": 175000000,
                    "permissive_docs": 100000,
                    "mean_script_purity": 0.962,
                },
            },
            "totals": {
                "docs": 150200,
                "words": 47015000,
                "chars": 235075000,
                "permissive_docs": 100020,
                "mean_script_purity": 0.965,
            },
        }
        md = render_dataset_card(stats, repo_id="Asadbuilds/GanjinaUrdu")
        self.assertTrue(md.startswith("---\n"))
        self.assertIn("size_categories:\n- 100K<n<1M", md)
        self.assertIn("config_name: heritage", md)
        self.assertIn("config_name: knowledge", md)
        self.assertIn("config_name: web_refined", md)
        self.assertIn("150,200", md)
        self.assertIn("@misc{ganjina_urdu_2026", md)

        self.assertIn("Asad (Asadbuilds)", md)

        benchmark = {
            "docs_sampled": 2000,
            "docs_modified_pct": 64.5,
            "arabic_codepoints_fixed": 42100,
            "invisibles_stripped": 3100,
            "pii_redactions": 85,
            "mean_script_purity_after": 0.9912,
            "tokenizer_id": "Qwen/Qwen2.5-0.5B",
            "tokens_per_word_before": 3.45,
            "tokens_per_word_after": 2.98,
            "token_reduction_pct": 13.62,
            "total_tokens_saved": 120000,
        }
        md_bench = render_dataset_card(
            stats,
            repo_id="Asadbuilds/GanjinaUrdu",
            benchmark=benchmark,
            doi="10.57967/hf/0000",
        )
        self.assertIn("Normalization and Tokenizer Benchmark", md_bench)
        self.assertIn("42,100", md_bench)
        self.assertIn("Token count change", md_bench)
        self.assertIn("-13.62%", md_bench)
        self.assertIn("https://doi.org/10.57967/hf/0000", md_bench)
        self.assertIn("doi    = {10.57967/hf/0000}", md_bench)

    def test_skip_docs_and_start_shard_and_normalization_impact(self) -> None:
        doc_a = (
            "پہلی دستاویز کا متن جو کافی طویل اور معیاری اردو پر مشتمل ہے تاکہ فلٹر سے گزر سکے۔ "
            "اس میں ادبی اور علمی اصطلاحات واضح طور پر بیان کی گئی ہیں اور جملے مکمل ہیں۔"
        )
        doc_b = (
            "دوسری دستاویز کا متن بھی مکمل اردو قواعد کے مطابق ہے اور اس میں سائنسی تحقیق کی اہمیت "
            "کو سادہ اور مؤثر پیرائے میں واضح کیا گیا ہے۔ جدید تعلیمی اداروں میں معیاری زبان اور درست "
            "املا کی تربیت سے طلبہ کی تحریری صلاحیتوں میں غیر معمولی بہتری آتی ہے۔"
        )
        records, summary = curate_tier3_stream(
            raw_items=[{"text": doc_a}, {"text": doc_b}],
            output_dir=PIPELINES_DIR,
            skip_docs=1,
            start_shard=4,
            dry_run=True,
        )
        self.assertEqual(summary.skipped_docs, 1)
        self.assertEqual(summary.total_seen, 1)
        self.assertEqual(summary.total_passed, 1)
        self.assertEqual(summary.next_start_shard, 4)
        self.assertIn("دوسری دستاویز", records[0]["text"])

        impact = compute_normalization_impact(["\ufeffكلامِ پاك يہ هے۔"])
        self.assertEqual(impact["docs_sampled"], 1)
        self.assertEqual(impact["docs_modified_pct"], 100.0)
        self.assertEqual(impact["arabic_codepoints_fixed"], 4)
        self.assertEqual(impact["invisibles_stripped"], 1)

    def test_preseeded_dedup_and_source_metadata(self) -> None:
        doc_seeded = (
            "یہ دستاویز پہلے سے ہب پر موجود ہے اور اسے دوبارہ شامل نہیں کیا جانا چاہیے تاکہ نقل سے بچا جا سکے۔ "
            "اس میں اردو زبان کے قواعد، املا کی درستگی اور جملوں کی ساخت مکمل طور پر معیاری رکھی گئی ہے "
            "تاکہ جدید لسانی ماڈلز کی تربیت میں کسی قسم کی تکرار شامل نہ ہو۔"
        )
        doc_new = (
            "نئی سائنسی تحقیق کے مطابق تعلیمی اور تحقیقی مواد کی ڈیجیٹل حفاظت لسانی ترقی کے لیے "
            "بنیادی اہمیت رکھتی ہے۔ معیاری اردو متن کی فراہمی جدید لسانی ماڈلز کی کارکردگی بہتر بناتی ہے "
            "اور تحقیق کاروں کے لیے قابل اعتماد علمی ذخیرہ فراہم کرتی ہے۔"
        )
        seeded_hash = analyze_document(doc_seeded, tier="web_refined", min_chars=0).dedup_hash

        hplt_records, hplt_summary = curate_tier3_stream(
            raw_items=[{"text": doc_seeded}, {"text": doc_new}],
            output_dir=PIPELINES_DIR,
            source_name="hplt2_urd",
            initial_seen_hashes={seeded_hash},
            dry_run=True,
        )
        self.assertEqual(hplt_summary.seeded_dedup_hashes, 1)
        self.assertEqual(hplt_summary.exact_duplicates_dropped, 1)
        self.assertEqual(hplt_summary.total_passed, 1)
        self.assertEqual(hplt_records[0]["license"], "CC0-1.0")
        self.assertTrue(hplt_records[0]["is_permissive"])

        cx_records, _ = curate_tier3_stream(
            raw_items=[{"text": doc_new}],
            output_dir=PIPELINES_DIR,
            source_name="culturax_ur",
            dry_run=True,
        )
        self.assertEqual(cx_records[0]["license"], "CulturaX-Research")
        self.assertFalse(cx_records[0]["is_permissive"])

        self.assertEqual(compute_size_category(647879), "100K<n<1M")
        self.assertEqual(compute_size_category(1500000), "1M<n<10M")


if __name__ == "__main__":
    unittest.main()
