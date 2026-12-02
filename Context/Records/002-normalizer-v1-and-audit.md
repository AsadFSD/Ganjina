# Record 002 — Ganjina Standard `v1.0` Normalizer & Sample Audit

**Date:** 2026-12-03  
**Phase:** Phase 2 (Normalizer Prototype, Unit Tests & Sample Audit)  
**Status:** Completed

---

## 1. What Was Built

1. **Public Repository Root (`README.md`, `LICENSE`):**
   - Added Apache License 2.0 (`LICENSE`) for code and technical specifications, keeping dataset row licenses explicitly separated per document.
   - Added `README.md` introducing **Ganjina (`Ganjina-Urdu` / گنجینہ)**, linking the GitHub repository (`AsadFSD/Ganjina`) and Hugging Face dataset (`Asadbuilds/GanjinaUrdu`), and documenting the 3-tier architecture and CLI usage.

2. **Standard `v1.0` Normalizer & Schema Builder (`Context/Pipelines/ganjina_normalizer.py`):**
   - Implemented with **zero external dependencies** (Python standard library only) so it runs identically on lightweight local hardware and inside Google Colab Pro.
   - Enforces selective Arabic Presentation Form decomposition (`ﷲ` → `اللہ`, `ﮎ` → `ک`, `ﯼ` → `ی`), Unicode NFC, invisible character & stray bidi cleanup, and ZWNJ hygiene (keeping inner-word ZWNJ such as `خوب‌صورت` and `می‌ں` while stripping stray boundary ZWNJ).
   - Maps Arabic/Persian codepoints (`ك`, `ي`, `ى`, `ه`, `ة`, `ۀ`) to canonical Urdu (`ک`, `ی`, `ہ`, `ۃ`, `ۂ`) while **strictly preserving** Bari Yeh (`ے`) and Do-Chashmee Heh (`ھ`) for aspirated consonants (`بھ`, `پھ`, `تھ`, `ٹھ`, `جھ`, `چھ`, `دھ`, `ڈھ`, `کھ`, `گھ`).
   - Includes standalone web boilerplate stripping, regex PII redaction (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`), Arabic/Persian/regional language discrimination, repetition checks, diacritic-stripped `dedup_hash`, and a 16-column Parquet record builder.

3. **Sample Suite & Automated Unit Tests:**
   - Created 10 handcrafted edge-case samples in `Context/Samples/normalizer_audit_samples.json`.
   - Created 8 unit tests in `Context/Pipelines/test_normalizer.py`.

---

## 2. Audit Catch & Refinement

During the initial sample audit run, inspecting per-character `script_purity` caught two omitted letters in `URDU_LETTERS` (`پ` and `ء`) plus PII placeholders (`[EMAIL]`, `[PHONE]`, `[CNIC]`, `[IP]`) lowering purity scores on redacted Urdu text. Both were fixed immediately:
- Added `پ` and `ء` to `URDU_LETTERS`.
- Excluded redaction placeholders when measuring `script_purity` so clean Urdu documents with redacted PII are not penalized.

---

## 3. Verification Results

- **Unit Tests (`python3 -m unittest discover -s Context/Pipelines -v`):** `8/8` tests passed (`OK` in `0.012s`).
- **Sample Audit (`python3 Context/Pipelines/ganjina_normalizer.py --audit-file Context/Samples/normalizer_audit_samples.json`):** `7/10` passed as expected:
  - **Passed (`script_purity = 1.0`):** Clean prose (`sample_01`), Arabic-keyboard leakage fixed (`sample_02`), aspirated `ھ` & `ے` preserved (`sample_03`), ZWNJ & invisibles cleaned (`sample_04`), heritage diacritics & presentation forms normalized (`sample_05`), 4 dummy PII items masked while keeping `1947` and `2026-12-03` intact (`sample_06`), and web boilerplate stripped (`sample_07`).
  - **Rejected:** Pure Arabic (`sample_08` → `non_urdu_language_suspected`), pure Persian (`sample_09` → `non_urdu_language_suspected`), and repeated-line spam (`sample_10` → `high_line_repetition(0.60>0.30)`).

### Real Before / After Example (`sample_02_arabic_keyboard_leakage`)
- **Before:** `\ufeffپاکستان اور برصغير كي تاريخ ميں ... رها هے ۔ ... فائده اٹھايا ؟`
- **After:** `پاکستان اور برصغیر کی تاریخ میں ... رہا ہے۔ ... فائدہ اٹھایا؟`

---

## 4. Next Step (Pending Approval per SOP #2)

- **Phase 3 — Tier 1 (`heritage`) & Tier 2 (`knowledge`) Curation:**
  - Audit and onboard our first open-licensed Urdu sources from `Context/Planning/source-registry.md` (starting with Urdu Wikisource / curated idioms & proverbs and clean Urdu Wikipedia) using `ganjina_normalizer.py` and saving clean Parquet-ready outputs via Colab Pro to `Asadbuilds/GanjinaUrdu`.
