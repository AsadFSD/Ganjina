from __future__ import annotations

import bz2
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
CONTEXT_DIR = TESTS_DIR.parent
PIPELINES_DIR = CONTEXT_DIR / "Pipelines"
SAMPLES_DIR = CONTEXT_DIR / "Samples"

if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from benchmark import compute_normalization_impact
from curation import (
    clean_wiki_text,
    curate_records,
    is_wiki_stub,
    iter_wikimedia_xml_bz2,
    load_text_directory,
    strip_wikitext,
)
from evaluate import (
    compute_language_model_metrics,
    format_ab_report,
    partition_train_eval,
)
from normalizer import (
    STANDARD_VERSION,
    analyze_document,
    build_ganjina_record,
    chunk_classical_text,
    clean_poetry_text,
    compute_dedup_hash,
    is_ocr_garbled,
    normalize_urdu_text,
    redact_pii,
    strip_boilerplate_lines,
    strip_diacritics,
)
from publisher import compute_size_category, render_dataset_card
from qualityv3 import (
    BenchmarkDecontaminator,
    MinHashLSHIndex,
    clean_paragraphs_v3,
    classify_urdu_domain,
    compute_repeat_ratios,
    score_urdu_edu,
)
from tokenizer import iter_clean_training_texts, summarize_fertility
from webstream import curate_tier3_stream, score_urdu_quality


class TestGanjinaV2Suite(unittest.TestCase):
    def test_canonical_urdu_mapping_and_preservation(self) -> None:
        raw = "\ufeffكلامِ پاك يہ هے كہ بھائي اور لڑكے گھر آئيں۔"
        norm = normalize_urdu_text(raw)
        self.assertNotIn("\u0643", norm)
        self.assertNotIn("\u064a", norm)
        self.assertNotIn("\u0647", norm)
        self.assertNotIn("\ufeff", norm)
        self.assertIn("کلامِ پاک", norm)
        self.assertIn("یہ ہے کہ", norm)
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
        self.assertNotEqual(norm_voc, strip_diacritics(norm_voc))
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

    def test_ocr_garble_detection(self) -> None:
        spaced_garble = (
            "ا ر د و ک ت ا ب م ی ں ع ل م و ا د ب ک ی ب ا ت ہ و ر ہ ی ہ ے "
            "ا و ر ی ہ م ت ن خ ر ا ب ا و س ی آ ر ک ی و ج ہ س ے ٹ و ٹ چ ک ا ہ ے"
        )
        self.assertTrue(is_ocr_garbled(spaced_garble))
        self.assertTrue(is_ocr_garbled("اردو متن میں ٹوٹا ہوا \ufffd حرف شامل ہے۔"))

        res = analyze_document(spaced_garble, tier="heritage", min_chars=50)
        self.assertFalse(res.passed)
        self.assertIn("ocr_garble_detected", res.rejection_reasons)

        clean_prose = (
            "اردو ادب کی تاریخ میں نثر نگاری نے سادگی، روانی اور فکری گہرائی اختیار کی ہے "
            "جس سے علمی اور سائنسی موضوعات کی تفہیم عام قارئین کے لیے ممکن ہوئی ہے۔"
        )
        self.assertFalse(is_ocr_garbled(clean_prose))

    def test_classical_text_chunking(self) -> None:
        para = (
            "اردو زبان کی تاریخ برصغیر کی مشترکہ تہذیب سے گہرا تعلق رکھتی ہے اور اس کے ذخیرے میں شاعری و نثر کے نایاب نمونے شامل ہیں۔ "
            "کلاسیکی مصنفین نے اپنی تحریروں میں اخلاقیات، تاریخ اور معاشرت کے نازک پہلوؤں کو نہایت دلکش انداز میں پیش کیا ہے۔"
        )
        long_text = "\n\n".join([para, para, para, para])
        chunks = chunk_classical_text(
            long_text,
            title="تذکرہ ادب",
            target_chars=500,
            min_chunk_chars=150,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("تذکرہ ادب\n\n"))
        for chunk in chunks:
            self.assertGreaterEqual(len(chunk), 150)

    def test_all_audit_samples_match_expectations(self) -> None:
        samples_path = SAMPLES_DIR / "audit-samples.json"
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
        self.assertEqual(len(samples), 10)
        for item in samples:
            res = analyze_document(item["text"], tier=item["tier"])
            self.assertEqual(
                res.passed,
                item["expected_pass"],
                f"Sample {item['id']} mismatch: reasons={res.rejection_reasons}",
            )
            if item["expected_pass"]:
                self.assertEqual(res.script_purity, 1.0)

    def test_parquet_schema_record_builder(self) -> None:
        samples = json.loads((SAMPLES_DIR / "audit-samples.json").read_text(encoding="utf-8"))
        first = samples[0]
        res = analyze_document(first["text"], tier=first["tier"])
        rec = build_ganjina_record(
            result=res,
            tier="knowledge",
            register="educational",
            domain="literature",
            era="modern",
            source="audit-sample",
            license_name="CC0-1.0",
            is_permissive=True,
            quality_score=4,
            ingested_at="2026-12-11",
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
        self.assertEqual(STANDARD_VERSION, "3.0.0")
        self.assertTrue(rec["id"].startswith("ganjina-knowledge-"))
        self.assertTrue(rec["is_permissive"])

    def test_clean_wiki_text_strips_sections_namespaces_and_citations(self) -> None:
        raw = (
            "لاہور پاکستان کا دوسرا بڑا شہر ہے[1]۔ اس کی تاریخ صدیوں پرانی ہے[حوالہ درکار]۔\n"
            "فائل:Lahore-gate.jpg\n"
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

    def test_tier1_idioms_seed_curation_and_hub_dedup(self) -> None:
        items = json.loads((SAMPLES_DIR / "urdu-idioms.json").read_text(encoding="utf-8"))
        self.assertEqual(len(items), 50)

        with_dup = list(items) + [dict(items[0])]
        records, summary = curate_records(
            raw_items=with_dup,
            source_name="urdu-idioms",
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
        for rec in records:
            self.assertTrue(rec["is_permissive"])
            self.assertEqual(rec["tier"], "heritage")
            self.assertEqual(rec["script_purity"], 1.0)

        preseeded = {records[0]["dedup_hash"]}
        _, summary_seeded = curate_records(
            raw_items=items[:5],
            source_name="urdu-idioms",
            default_tier="heritage",
            default_register="idiom",
            default_domain="culture",
            default_era="classical",
            default_license="CC0-1.0",
            default_is_permissive=True,
            initial_seen_hashes=preseeded,
        )
        self.assertEqual(summary_seeded.total_passed, 4)
        self.assertEqual(summary_seeded.duplicates_dropped, 1)

    def test_heritage_prose_and_text_directory_curation(self) -> None:
        prose_items = json.loads((SAMPLES_DIR / "heritage-prose.json").read_text(encoding="utf-8"))
        self.assertEqual(len(prose_items), 6)
        records, summary = curate_records(
            raw_items=prose_items,
            source_name="heritage-prose",
            default_tier="heritage",
            default_register="literary",
            default_domain="literature",
            default_era="classical",
            default_license="CC0-1.0",
            default_is_permissive=True,
        )
        self.assertEqual(summary.total_passed, 6)
        self.assertEqual(summary.mean_script_purity, 1.0)
        self.assertTrue(all(rec["tier"] == "heritage" for rec in records))

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "dastan-sample.txt"
            book_path.write_text(
                "\n\n".join(item["text"] for item in prose_items),
                encoding="utf-8",
            )
            loaded = load_text_directory(Path(tmpdir), target_chars=600, min_chunk_chars=200)
            self.assertGreaterEqual(len(loaded), 3)
            dir_records, dir_summary = curate_records(
                raw_items=loaded,
                source_name="classical-books",
                default_tier="heritage",
                default_register="literary",
                default_domain="literature",
                default_era="classical",
                default_license="CC0-1.0",
                default_is_permissive=True,
            )
            self.assertEqual(dir_summary.total_passed, len(loaded))
            self.assertTrue(dir_records[0]["text"].startswith("dastan sample"))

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
            source_name="urdu-poetry",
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

    def test_score_urdu_quality_tiers(self) -> None:
        low = "یہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ\nیہ جملہ"
        self.assertLessEqual(score_urdu_quality(low, 1.0, 8), 1)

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
        self.assertGreaterEqual(score_urdu_quality(rich, 1.0, 35), 4)

    def test_curate_tier3_stream_exact_and_prefix_dedup(self) -> None:
        base_prefix = (
            "پاکستان میں جدید زراعت کے فروغ کے لیے نئے آبپاشی نظام اور بہتر بیجوں کا استعمال تیزی سے "
            "بڑھ رہا ہے جس سے کسانوں کی پیداوار میں نمایاں اضافہ ہو رہا ہے۔ ماہرین کا کہنا ہے کہ موسمیاتی "
            "تبدیلیوں کے پیش نظر محفوظ طریقے اپنانا وقت کی اہم ضرورت ہے۔ "
        )
        doc1 = base_prefix + "اس حوالے سے مختلف تحقیقی ادارے کسانوں کو عملی تربیت بھی فراہم کر رہے ہیں۔"
        doc_near_dup = base_prefix + "مقامی منڈیوں میں اس کے مثبت اثرات جلد نظر آنا شروع ہو جائیں گے۔"
        doc_distinct = (
            "سائنس اور ٹیکنالوجی کے میدان میں مصنوعی ذہانت نے تعلیمی وسائل، ترجمے اور تحقیق کے نئے دروازے "
            "کھول دیے ہیں۔ علاقائی اور قومی زبانوں کے لیے معیاری لسانی ڈیٹا کی تیاری اس بات کو یقینی بناتی ہے "
            "کہ ڈیجیٹل ٹولز مقامی ثقافت اور درست قواعد کے مطابق کام کر سکیں۔"
        )

        items = [
            {"text": doc1},
            {"text": doc1},
            {"text": doc_near_dup},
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

    def test_preseeded_dedup_source_metadata_and_gold_mode(self) -> None:
        doc_seeded = (
            "یہ دستاویز پہلے سے ہب پر موجود ہے اور اسے دوبارہ شامل نہیں کیا جانا چاہیے تاکہ نقل سے بچا جا سکے۔ "
            "اس میں اردو زبان کے قواعد، املا کی درستگی اور جملوں کی ساخت مکمل طور پر معیاری رکھی گئی ہے "
            "تاکہ جدید لسانی ماڈلز کی تربیت میں کسی قسم کی تکرار شامل نہ ہو۔"
        )
        doc_basic = (
            "نئی سائنسی تحقیق کے مطابق تعلیمی اور تحقیقی مواد کی ڈیجیٹل حفاظت لسانی ترقی کے لیے "
            "بنیادی اہمیت رکھتی ہے۔ معیاری اردو متن کی فراہمی جدید لسانی ماڈلز کی کارکردگی بہتر بناتی ہے "
            "اور تحقیق کاروں کے لیے قابل اعتماد علمی ذخیرہ فراہم کرتی ہے۔"
        )
        doc_gold = (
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
        seeded_hash = analyze_document(doc_seeded, tier="web_refined", min_chars=0).dedup_hash

        hplt_records, hplt_summary = curate_tier3_stream(
            raw_items=[{"text": doc_seeded}, {"text": doc_basic}],
            output_dir=PIPELINES_DIR,
            source_name="hplt3",
            initial_seen_hashes={seeded_hash},
            dry_run=True,
        )
        self.assertEqual(hplt_summary.seeded_dedup_hashes, 1)
        self.assertEqual(hplt_summary.exact_duplicates_dropped, 1)
        self.assertEqual(hplt_summary.total_passed, 1)
        self.assertEqual(hplt_records[0]["license"], "CC0-1.0")
        self.assertTrue(hplt_records[0]["is_permissive"])

        cx_records, _ = curate_tier3_stream(
            raw_items=[{"text": doc_basic}],
            output_dir=PIPELINES_DIR,
            source_name="culturax",
            dry_run=True,
        )
        self.assertEqual(cx_records[0]["license"], "CulturaX-Research")
        self.assertFalse(cx_records[0]["is_permissive"])

        gold_records, gold_summary = curate_tier3_stream(
            raw_items=[{"text": doc_basic}, {"text": doc_gold}],
            output_dir=PIPELINES_DIR,
            source_name="fineweb2",
            gold_only=True,
            dry_run=True,
        )
        self.assertEqual(gold_summary.total_passed, 1)
        self.assertEqual(gold_summary.low_quality_dropped, 1)
        self.assertGreaterEqual(gold_records[0]["quality_score"], 4)

    def test_skip_docs_and_normalization_impact(self) -> None:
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

    def test_tokenizer_helpers(self) -> None:
        raw_texts = [
            "كلامِ پاك يہ هے كہ علم و ادب انسان كو شعور اور بصیرت عطا كرتا هے اور نئي راہيں دکھاتا هے۔",
            "مختصر",
        ]
        cleaned = list(iter_clean_training_texts(raw_texts, min_chars=40))
        self.assertEqual(len(cleaned), 1)
        self.assertIn("کلامِ پاک", cleaned[0])

        summary = summarize_fertility(
            cleaned,
            lambda t: list(range(len(t.split()) * 2)),
            label="synthetic-tok",
        )
        self.assertEqual(summary["tokenizer"], "synthetic-tok")
        self.assertEqual(summary["docs"], 1)
        self.assertEqual(summary["tokens_per_word"], 2.0)

    def test_evaluate_helpers(self) -> None:
        nll = 100.0 * math.log(4.0)
        metrics = compute_language_model_metrics(
            total_nll_nats=nll,
            total_tokens=100,
            total_utf8_bytes=200,
        )
        self.assertAlmostEqual(metrics["perplexity"], 4.0, places=3)
        self.assertAlmostEqual(metrics["bits_per_byte"], 1.0, places=3)

        texts = [
            "اردو ادب کی تاریخ بہت قدیم ہے اور اس میں کئی نامور شعرا شامل ہیں۔",
            "اردو ادب کی تاریخ بہت قدیم ہے اور اس میں کئی نامور شعرا شامل ہیں۔",
            "سائنس اور ٹیکنالوجی کے میدان میں نئی ایجادات مسلسل سامنے آ رہی ہیں۔",
            "تاریخ اور جغرافیہ کا علم انسانی معاشرے کو سمجھنے میں مددگار ہے۔",
        ]
        eval_split, train_split = partition_train_eval(texts, eval_size=1)
        self.assertEqual(len(eval_split), 1)
        self.assertEqual(len(train_split), 2)
        self.assertEqual(
            {compute_dedup_hash(t) for t in eval_split}
            & {compute_dedup_hash(t) for t in train_split},
            set(),
        )

        ab = format_ab_report(
            model_id="Qwen/Qwen2.5-0.5B",
            steps=300,
            eval_docs=200,
            raw_metrics={"perplexity": 20.0, "bits_per_byte": 1.2},
            ganjina_metrics={"perplexity": 15.0, "bits_per_byte": 0.9},
        )
        self.assertEqual(ab["ppl_reduction_pct"], 25.0)
        self.assertEqual(ab["bpb_reduction_pct"], 25.0)

    def test_render_dataset_card_v2_sections(self) -> None:
        stats = {
            "has_gold_split": True,
            "gold_docs": 900000,
            "tiers": {
                "heritage": {
                    "docs": 1200,
                    "words": 150000,
                    "chars": 750000,
                    "permissive_docs": 1200,
                    "mean_script_purity": 0.995,
                },
                "knowledge": {
                    "docs": 88497,
                    "words": 33575724,
                    "chars": 162222842,
                    "permissive_docs": 0,
                    "mean_script_purity": 0.9795,
                },
                "web_refined": {
                    "docs": 1559164,
                    "words": 853876927,
                    "chars": 4060394037,
                    "permissive_docs": 1559164,
                    "mean_script_purity": 0.9928,
                },
            },
            "totals": {
                "docs": 1648861,
                "words": 887602651,
                "chars": 4223366879,
                "permissive_docs": 1560364,
                "mean_script_purity": 0.9921,
            },
        }
        benchmark = {
            "docs_sampled": 2000,
            "docs_modified_pct": 64.05,
            "arabic_codepoints_fixed": 54416,
            "invisibles_stripped": 0,
            "pii_redactions": 43,
            "mean_script_purity_after": 0.9862,
            "tokenizer_id": "Qwen/Qwen2.5-0.5B",
            "tokens_per_word_before": 3.037,
            "tokens_per_word_after": 3.0788,
            "token_reduction_pct": -0.47,
            "total_tokens_saved": -16455,
        }
        tokenizer_report = {
            "vocab_size": 32768,
            "train_docs": 250000,
            "eval_docs": 2000,
            "baseline": {
                "tokenizer": "Qwen/Qwen2.5-0.5B",
                "tokens_per_word": 3.0788,
                "chars_per_token": 1.54,
                "tokens": 3493115,
            },
            "native": {
                "tokenizer": "Ganjina-Urdu-BPE-32768",
                "tokens_per_word": 1.32,
                "chars_per_token": 3.59,
                "tokens": 1497000,
            },
            "fertility_improvement_pct": 57.13,
        }
        evaluation_report = {
            "model_id": "Qwen/Qwen2.5-0.5B",
            "steps": 300,
            "eval_docs": 200,
            "raw_web": {"perplexity": 18.4, "bits_per_byte": 1.15},
            "ganjina_curated": {"perplexity": 14.2, "bits_per_byte": 0.94},
            "ppl_reduction_pct": 22.83,
            "bpb_reduction_pct": 18.26,
        }
        md = render_dataset_card(
            stats,
            repo_id="Asadbuilds/GanjinaUrdu",
            benchmark=benchmark,
            tokenizer_report=tokenizer_report,
            evaluation_report=evaluation_report,
            doi="10.57967/hf/0000",
        )
        self.assertTrue(md.startswith("---\n"))
        self.assertIn("size_categories:\n- 1M<n<10M", md)
        self.assertIn("- data/tier1_heritage/*.parquet", md)
        self.assertNotIn("data/*/*.parquet", md)
        self.assertIn("config_name: gold", md)
        self.assertIn("900,000", md)
        self.assertIn("1,648,861", md)
        self.assertIn("Token count change", md)
        self.assertIn("+0.47%", md)
        self.assertIn("Native Urdu Tokenizer Benchmark", md)
        self.assertIn("57.13%", md)
        self.assertIn("Language Model Evaluation", md)
        self.assertIn("22.83%", md)
        self.assertIn("https://doi.org/10.57967/hf/0000", md)
        self.assertEqual(compute_size_category(647879), "100K<n<1M")
        self.assertEqual(compute_size_category(1647879), "1M<n<10M")

    def test_clean_poetry_text_preserves_verses_and_strips_roman(self) -> None:
        raw = (
            "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\n"
            "Hazaaron khwahishen aisi ke har khwahish pe dam nikle\n"
            "---\n"
            "بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے\n"
        )
        cleaned = clean_poetry_text(raw)
        self.assertIn("ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے", cleaned)
        self.assertIn("بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے", cleaned)
        self.assertNotIn("Hazaaron", cleaned)
        self.assertNotIn("---", cleaned)

    def test_strip_wikitext_and_iter_wikimedia_xml_bz2(self) -> None:
        xml_doc = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">
  <page>
    <title>باغ و بہار</title>
    <ns>0</ns>
    <revision>
      <text>{{معلومات کتاب|مصنف=میر امن}}
'''باغ و بہار''' اردو نثر کی ایک [[کلاسیکی ادب|قدیم]] داستان ہے جسے فورٹ ولیم کالج میں لکھا گیا۔&lt;ref&gt;حوالہ&lt;/ref&gt;
یہ کتاب سادہ اور بامحاورہ اردو زبان میں لکھی گئی اور اردو نثر کی تاریخ میں سنگ میل کی حیثیت رکھتی ہے۔
[[زمرہ:اردو داستان]]
== حوالہ جات ==
تفصیل</text>
    </revision>
  </page>
  <page>
    <title>رجوع</title>
    <ns>0</ns>
    <revision>
      <text>#REDIRECT [[باغ و بہار]]</text>
    </revision>
  </page>
  <page>
    <title>تبادلۂ خیال</title>
    <ns>1</ns>
    <revision>
      <text>یہ صفحہ مرکزی دائرے میں نہیں ہے۔</text>
    </revision>
  </page>
</mediawiki>"""
        bz2_bytes = bz2.compress(xml_doc.encode("utf-8"))
        with bz2.BZ2File(io.BytesIO(bz2_bytes), "rb") as stream:
            items = list(iter_wikimedia_xml_bz2(stream))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "باغ و بہار")
        self.assertIn("قدیم داستان ہے", items[0]["text"])
        self.assertNotIn("معلومات کتاب", items[0]["text"])
        self.assertNotIn("زمرہ", items[0]["text"])
        self.assertNotIn("تفصیل", items[0]["text"])

    def test_curate_ghazals_and_shers_poetry_mode(self) -> None:
        items = [
            {
                "poet": "علامہ اقبال",
                "sher": (
                    "ستاروں سے آگے جہاں اور بھی ہیں\n"
                    "Sitaron se aage jahan aur bhi hain\n"
                    "ابھی عشق کے امتحاں اور بھی ہیں"
                ),
            },
            {
                "poet": "Roman Only",
                "sher": "Yeh sirf roman urdu ka sher hai jo reject hona chahiye.",
            },
        ]
        records, summary = curate_records(
            raw_items=items,
            source_name="urdu-shers",
            default_tier="heritage",
            default_register="poetry",
            default_domain="literature",
            default_era="classical",
            default_license="unknown-open-hf",
            default_is_permissive=False,
            is_poetry=True,
            min_chars=35,
        )
        self.assertEqual(summary.total_passed, 1)
        self.assertEqual(summary.total_rejected, 1)
        self.assertIn("علامہ اقبال", records[0]["text"])
        self.assertNotIn("Sitaron", records[0]["text"])

    def test_strict_purity_and_ocr_gate_for_archive_books(self) -> None:
        items = [
            {
                "text": (
                    "فسانۂ عجائب اردو نثر کی ایک اہم کلاسیکی داستان ہے جس میں لکھنؤ کی تہذیب "
                    "اور معاشرت کی عکاسی نہایت دلکش انداز میں کی گئی ہے۔ اس کے مصنف رجب علی بیگ سرور تھے "
                    "جنہوں نے مقفع اور مسجع نثر میں یہ کتاب تصنیف کی۔"
                )
            },
            {
                "text": "ا ر د و ا د ب ک ی ا ی ک ق د ی م ک ت ا ب ج و ب ہ ت ا ہ م ہ ے ا و ر ا س م ی ں ک ئ ی ق ص ے ہ ی ں۔"
            },
        ]
        records, summary = curate_records(
            raw_items=items,
            source_name="archive-pd-books",
            default_tier="heritage",
            default_register="literary",
            default_domain="literature",
            default_era="classical",
            default_license="PD",
            default_is_permissive=True,
            min_chars=100,
            min_script_purity=0.90,
        )
        self.assertEqual(summary.total_passed, 1)
        self.assertEqual(summary.total_rejected, 1)
        self.assertIn("ocr_garble_detected", summary.rejection_counts)


class TestGanjinaV3Suite(unittest.TestCase):
    def test_minhash_lsh_detects_near_duplicates_and_persists(self) -> None:
        doc1 = (
            "لاہور پاکستان کا ایک تاریخی اور ثقافتی شہر ہے جہاں بادشاہی مسجد اور مینار پاکستان واقع ہیں۔ "
            "اس شہر کی ادبی روایات صدیوں پرانی ہیں اور یہاں بڑے بڑے شعراء گزرے ہیں۔"
        )
        doc2 = (
            "لاہور پاکستان کا ایک تاریخی اور ثقافتی شہر ہے جہاں بادشاہی مسجد اور مینار پاکستان واقع ہیں۔ "
            "اس شہر کی ادبی روایات صدیوں پرانی ہیں اور یہاں بڑے بڑے شعراء گزرے ہیں مزید پڑھیں۔"
        )
        doc3 = (
            "سائنسی تحقیق میں مشاہدہ اور تجربہ بنیادی حیثیت رکھتے ہیں تاکہ فطری قوانین کو سمجھا جا سکے۔ "
            "جدید کمپیوٹر ٹیکنالوجی نے دنیا بھر میں تعلیم اور معیشت کے نظام کو بدل دیا ہے۔"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "lsh.json"
            idx = MinHashLSHIndex()
            self.assertFalse(idx.check_and_add(doc1))
            self.assertTrue(idx.check_and_add(doc2))
            idx.save_checkpoint(ckpt)

            reloaded = MinHashLSHIndex.load_checkpoint(ckpt)
            self.assertTrue(reloaded.is_near_duplicate(doc2))
            self.assertFalse(reloaded.check_and_add(doc3))

    def test_clean_paragraphs_v3_strips_boilerplate_and_dups(self) -> None:
        raw = (
            "اردو ادب میں نثر نگاری کی ایک طویل اور شاندار تاریخ موجود ہے۔\n"
            "اردو ادب میں نثر نگاری کی ایک طویل اور شاندار تاریخ موجود ہے۔\n"
            "مزید خبریں پڑھیں اور سبسکرائب کریں\n"
            "All rights reserved privacy policy\n"
            "اس مقالے میں ہم کلاسیکی اردو شاعری کے اہم اسالیب کا جائزہ لیں گے۔"
        )
        cleaned, stripped = clean_paragraphs_v3(raw)
        self.assertEqual(stripped, 3)
        self.assertEqual(cleaned.count("شاندار تاریخ موجود ہے"), 1)
        self.assertNotIn("privacy policy", cleaned)

    def test_benchmark_decontaminator_catches_13gram_overlap(self) -> None:
        eval_text = (
            "پاکستان اور جنوبی ایشیا کی تاریخ میں تعلیمی اداروں اور کتب خانوں نے علم و دانش کے فروغ میں اہم کردار ادا کیا ہے۔"
        )
        clean_text = (
            "سمندری حیات کے تحفظ کے لیے عالمی سطح پر نئے قوانین اور ماحولیاتی منصوبے ترتیب دیے جا رہے ہیں۔"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            hpath = Path(tmpdir) / "eval-13grams.json"
            dec = BenchmarkDecontaminator(ngram_size=13)
            dec.add_texts([eval_text], source_label="eval")
            dec.save_hashes(hpath)

            reloaded = BenchmarkDecontaminator.load_hashes(hpath)
            self.assertTrue(reloaded.is_contaminated(eval_text))
            self.assertFalse(reloaded.is_contaminated(clean_text))
            audit = reloaded.audit_texts([eval_text, clean_text])
            self.assertEqual(audit["contaminated_count"], 1)

    def test_domain_classifier_and_urdu_edu_scorer(self) -> None:
        lit = "اس غزل کے ہر شعر میں شاعر نے استعارہ اور مصرع کی خوبصورتی کو کلاسیکی ادب کے مطابق برتا ہے۔"
        stem = "سائنسی تحقیق اور ریاضی کی مساوات جدید کمپیوٹر ٹیکنالوجی اور طبیعیات میں بنیادی حیثیت رکھتی ہیں۔"
        self.assertEqual(classify_urdu_domain(lit), "literature")
        self.assertEqual(classify_urdu_domain(stem), "education_stem")

        rich_doc = (
            "سائنسی طریقہ کار میں مشاہدہ، تجربہ اور منطقی تجزیہ بنیادی حیثیت رکھتے ہیں۔ "
            "جب محققین کسی قدرتی مظہر کا مطالعہ کرتے ہیں تو وہ سب سے پہلے مستند اعداد و شمار جمع کرتے ہیں "
            "اور پھر تجربہ گاہ میں ان کی تصدیق کرتے ہیں۔ جدید دور میں کمپیوٹر اور ریاضی نے اس عمل کو مزید تیز کر دیا ہے۔ "
            "طلبہ اور اساتذہ کے لیے ضروری ہے کہ وہ سائنسی اصولوں کو روزمرہ زندگی کے مسائل حل کرنے کے لیے استعمال کریں۔"
        )
        score = score_urdu_edu(rich_doc, script_purity=0.99, urdu_marker_hits=10)
        self.assertGreaterEqual(score, 4)

    def test_compute_repeat_ratios_flags_loops(self) -> None:
        loop_text = "\n".join(["یہ ایک بار بار دہرائی جانے والی سطر ہے۔"] * 6)
        ng_rep, ln_rep = compute_repeat_ratios(loop_text)
        self.assertGreater(ng_rep, 0.5)
        self.assertGreater(ln_rep, 0.5)

    def test_webstream_checkpoint_resume_avoids_duplicates(self) -> None:
        items = [
            {
                "text": (
                    "لاہور اور کراچی کی ادبی محفلوں میں کلاسیکی شاعری، افسانہ نگاری اور اردو نثر پر "
                    "تفصیلی گفتگو ہوتی رہتی ہے اور نئے لکھنے والوں کی حوصلہ افزائی کی جاتی ہے کہ وہ معیاری ادب تخلیق کریں۔ "
                    "اس کے ساتھ ساتھ جامعات میں لسانیات اور تنقید پر تحقیقی مقالات بھی شائع کیے جاتے ہیں۔"
                )
            },
            {
                "text": (
                    "پاکستان کے شمالی علاقہ جات میں برف پوش پہاڑ، سرسبز وادیاں اور شفاف جھیلیں سیاحوں کی "
                    "توجہ کا مرکز ہیں جہاں ہر سال لاکھوں لوگ قدرتی حسن دیکھنے آتے ہیں۔ "
                    "ان علاقوں کی مقامی ثقافت، مہمان نوازی اور تاریخی مقامات دنیا بھر میں مشہور ہیں۔"
                )
            },
        ]
        from unittest.mock import patch
        import webstream

        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            webstream, "write_and_maybe_upload_shard", return_value=Path(tmpdir) / "s.parquet"
        ):
            tmp = Path(tmpdir)
            out_dir = tmp / "shards"
            ckpt_dir = tmp / "ckpts"
            _, s1 = curate_tier3_stream(
                raw_items=items,
                output_dir=out_dir,
                source_name="fineweb2",
                max_docs=1,
                shard_size=1,
                checkpoint_dir=ckpt_dir,
            )
            self.assertEqual(s1.shards_written, 1)
            self.assertTrue((ckpt_dir / "fineweb2-checkpoint.json").exists())

            _, s2 = curate_tier3_stream(
                raw_items=items,
                output_dir=out_dir,
                source_name="fineweb2",
                max_docs=1,
                shard_size=1,
                checkpoint_dir=ckpt_dir,
                resume=True,
            )
            self.assertEqual(s2.skipped_docs, 1)
            self.assertEqual(s2.next_start_shard, 2)

    def test_publisher_v3_renders_all_splits_and_purity_audit(self) -> None:
        stats = {
            "has_gold_split": True,
            "gold_docs": 1000000,
            "has_instruct_split": True,
            "instruct_docs": 150000,
            "has_parallel_split": True,
            "parallel_docs": 500000,
            "has_eval_split": True,
            "eval_docs": 5000,
            "tiers": {
                "heritage": {"docs": 25000, "words": 7000000, "chars": 30000000, "permissive_docs": 25000, "mean_script_purity": 0.999},
            },
            "totals": {"docs": 25000, "words": 7000000, "chars": 30000000, "permissive_docs": 25000, "mean_script_purity": 0.999},
            "quality_distribution": {"5": 25000},
        }
        purity_audit = {
            "docs_audited": 10000,
            "mean_script_purity": 0.9935,
            "broken_utf8_docs": 0,
            "unmasked_pii_hits": 0,
            "near_duplicate_rate_pct": 0.42,
            "repetitive_boilerplate_rate_pct": 0.15,
            "benchmark_contamination_hits": 0,
        }
        card = render_dataset_card(stats, purity_audit=purity_audit)
        self.assertIn("config_name: instruct", card)
        self.assertIn("config_name: parallel", card)
        self.assertIn("config_name: eval", card)
        self.assertIn("7-Gate Purity & Decontamination Audit", card)
        self.assertIn("Asadbuilds/Bayaan-4B", card)

    def test_upgraded_ocr_and_non_urdu_detectors(self) -> None:
        from normalizer import is_ocr_garbled

        reversed_ocr = (
            "ئل روف ذ رس نین ےتا ےنا را کیا خذتکا انا ریس لام ضا شض ےکی "
            "سےا ھا الام و لیوات تراانھ سے ضا بنا نین سےاٹھا ےہ ںیم ےک ےس"
        )
        self.assertTrue(is_ocr_garbled(reversed_ocr))

        fragmented_archive = (
            "ںہ ی ٹ ا مب کا ضرع ط وہ انس ریم ی وت ویر رر بچہ رہ ائمیس امام "
            "مس نس سا ا سج رودص ہد سور وا مو نف ہ ہی مر سر مہرد رادروز دن پر چ ا سے"
        )
        self.assertTrue(is_ocr_garbled(fragmented_archive))

        uyghur_text = (
            "بیرینچیدین، ئۆتمۈشتیکی بارلیق کیشیلہرگہ چین کۆڭلیمیزدین رہھمہت ئېیتیمیز "
            "ۋاقیت ئۇچیدۇ کۆزنی یۇمۇپ ئاچقۇچہ ئۆتۈپ کہتتی ھازیر مارت جۇڭگودا ئیشلہپچیقارغۇچیلار "
            "بارلیق خەلقئارالیق تەشكىلاتلار بىلەن ھەمكارلىق ئورنىتىش ئۈچۈن تىرىشىۋاتىمىز"
        )
        uyghur_res = analyze_document(uyghur_text, tier="web_refined", min_chars=50)
        self.assertFalse(uyghur_res.passed)

        shahmukhi_text = (
            "سلطنت عثمانیہ اک سلطنت سی جہنوں ترک قبیلیاں نے عثمان دی آگوی وچ اتلے لیندے "
            "اناطولیہ وچ مڈھ رکھیا محمد فاتح نے قسطنطنیہ فتح کیتا تے ایہہ دنیا دی وڈی طاقت بن گئی "
            "بعد وچ یورپ افریقہ تے ایشیا دے کئی حصے اس سلطنت وچ شامل ہو گئے سن"
        )
        shahmukhi_res = analyze_document(shahmukhi_text, tier="web_refined", min_chars=50)
        self.assertFalse(shahmukhi_res.passed)
        self.assertIn("non_urdu_language_suspected", shahmukhi_res.rejection_reasons)

    def test_scrub_parquet_file_removes_garble_and_unescapes_newlines(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")

        from scrubv3 import scrub_parquet_file

        clean_urdu = (
            "اردو ادب اور لسانیات کی تاریخ میں انیسویں صدی کو ایک بنیادی سنگ میل کی حیثیت حاصل ہے۔\\n"
            "اس عہد میں نثر نگاری نے سادگی، روانی اور فکری گہرائی اختیار کی جس سے علمی موضوعات کو "
            "عام قاری تک پہنچانا ممکن ہوا۔"
        )
        reversed_ocr = (
            "ئل روف ذ رس نین ےتا ےنا را کیا ےکی ےہ ںیم ےک ےس وک ےن "
            "اور مزید کچھ الفاظ جو صرف ٹیسٹ کے لیے شامل کیے گئے ہیں"
        )
        uyghur_text = (
            "بیرینچیدین، ئۆتمۈشتیکی بارلیق کیشیلہرگہ چین کۆڭلیمیزدین رہھمہت ئېیتیمیز "
            "ۋاقیت ئۇچیدۇ کۆزنی یۇمۇپ ئاچقۇچہ ئۆتۈپ کہتتی ھازیر مارت جۇڭگودا ئیشلہپچیقارغۇچیلار "
            "بارلیق خەلقئارالیق تەشكىلاتلار بىلەن ھەمكارلىق ئورنىتىش"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.parquet"
            out_path = Path(tmpdir) / "out.parquet"
            table = pa.Table.from_pylist(
                [
                    {"id": "1", "text": clean_urdu},
                    {"id": "2", "text": reversed_ocr},
                    {"id": "3", "text": uyghur_text},
                ]
            )
            pq.write_table(table, in_path)
            before, after, changed = scrub_parquet_file(
                in_path,
                out_path,
                is_instruct=False,
                unescape_newlines=True,
            )
            self.assertEqual(before, 3)
            self.assertEqual(after, 1)
            self.assertTrue(changed)
            out_rows = pq.read_table(out_path).to_pylist()
            self.assertEqual(len(out_rows), 1)
            self.assertEqual(out_rows[0]["id"], "1")
            self.assertNotIn("\\n", out_rows[0]["text"])
            self.assertIn("\n", out_rows[0]["text"])


if __name__ == "__main__":
    unittest.main()
