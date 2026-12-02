# Record 003 — Phase 3 Tier 1 & Tier 2 Curation Pipeline

**Date:** 2026-12-03  
**Phase:** Phase 3 (Tier 1 Heritage & Tier 2 Knowledge Pipeline)  
**Status:** Local Pipeline & Dry-Run Verified (Ready for Colab Pro Execution)

---

## 1. What Was Built

1. **Tier 1 & Tier 2 Curation Script (`Context/Pipelines/curate_tier1_tier2.py`):**
   - Uses lazy cloud imports (`datasets`, `pyarrow`, `huggingface_hub`) so all core logic and local dry-runs run with Python standard library only.
   - Adds Wikimedia-specific cleaning (`clean_wiki_text`) to strip trailing sections (`حوالہ جات`, `مزید دیکھیے`, `بیرونی روابط`, `External links`, `References`, `See also`), namespace/category lines (`زمرہ:`, `فائل:`, `Category:`), and inline citations (`[1]`, `[حوالہ درکار]`).
   - Adds `is_wiki_stub` to filter out short articles (`< 250` chars) and automated village/location bot-stubs (`< 400` chars).
   - Auto-resolves the latest `*.ur` snapshots on Hugging Face (`wikimedia/wikipedia`, `wikimedia/wikisource`) via `resolve_wikimedia_config`.
   - Enforces exact cross-document deduplication on `dedup_hash`, writes strongly-typed 16-column `zstd`-compressed Parquet shards, and reads `HF_TOKEN` strictly from environment variables for safe Hub uploads to `Asadbuilds/GanjinaUrdu`.

2. **Tier 1 Heritage Seed Dataset (`Context/Samples/tier1_urdu_idioms_seed.json`):**
   - Created 20 original, `CC0-1.0` (`is_permissive = true`) entries covering classic Urdu idioms (*muhawaray*) and proverbs (*zarb-ul-amsal*), each with figurative meaning and an example sentence.

3. **Tests & Colab Pro Runbook:**
   - Added `Context/Pipelines/test_curate_tier1_tier2.py` testing Wikimedia cleaning, stub rejection, exact deduplication, and 16-column schema completeness.
   - Added `Context/Pipelines/colab_phase3_runner.md` with 4 copy-paste cells to clone the repo, load `HF_TOKEN` securely from Colab Secrets, dry-run 500 Wikimedia docs, and push Tier 1 & Tier 2 Parquet shards to `Asadbuilds/GanjinaUrdu`.
   - Updated `Context/Planning/source-registry.md` statuses for `Urdu Wikisource`, `Open-Curated Urdu Idioms & Proverbs`, and `Urdu Wikipedia (urwiki)` to `Ready for Colab Audit`.

---

## 2. Verification Results

- **Full Unit Test Suite (`python3 -m unittest discover -s Context/Pipelines -v`):** `11/11` tests passed (`OK` in `0.037s`).
- **Local Dry-Run (`curate_tier1_tier2.py --source local_json --input-file Context/Samples/tier1_urdu_idioms_seed.json --dry-run`):**
  - `total_seen`: `20`
  - `total_passed`: `20` (`pass_rate`: `1.0`)
  - `mean_script_purity`: `1.0`
  - `total_chars`: `5062`, `total_words`: `1121`

---

## 3. Next Step

1. Push the repository to GitHub (`AsadFSD/Ganjina`).
2. Run the 4 cells in `Context/Pipelines/colab_phase3_runner.md` inside Google Colab Pro (starting with Cell 3's `--dry-run --max-docs 500` audit on `urwikisource` and `urwiki`, then Cell 4 to push clean Parquet shards to `Asadbuilds/GanjinaUrdu`).
3. Once Tier 1 & Tier 2 are uploaded and audited, proceed to **Phase 4 (Tier 3 Refined Open Web + GPU Quality Classifier)**!
