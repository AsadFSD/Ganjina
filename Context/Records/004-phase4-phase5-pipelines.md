# Record 004 — Phase 4 & Phase 5 Pipelines (Tier 3 Web & Live Dataset Card)

**Date:** 2026-12-03  
**Phase:** Phase 4 (Tier 3 Refined Open Web) & Phase 5 (Dataset Card Publisher)  
**Status:** Built & Locally Unit-Tested (Ready for Colab Pro Execution)

---

## 1. What Was Built

1. **Tier 3 Open Web Streaming & Quality-Scoring Pipeline (`Context/Pipelines/curate_tier3_web.py`):**
   - Streams `HuggingFaceFW/fineweb-2` (`urd_Arab`) without touching local disk.
   - Applies Ganjina Standard `v1.0` normalization, purity checks, and PII redaction.
   - Performs two-stage memory-safe deduplication (exact `dedup_hash` + 200-char normalized prefix hash to drop scraped mirror duplicates).
   - Scores every document from `0` to `5` using a fast deterministic Urdu quality & lexical-diversity rubric (`score_urdu_quality`).
   - Writes `zstd`-compressed Parquet shards (`25,000` rows per shard), uploads each shard immediately to `data/tier3_web_refined/` on `Asadbuilds/GanjinaUrdu`, and cleans up temporary shard files when `--cleanup-shards` is enabled.

2. **Phase 5 Live Dataset Card Publisher (`Context/Pipelines/publish_dataset_card.py`):**
   - Lists and inspects all uploaded `.parquet` files across Tier 1, Tier 2, and Tier 3 on Hugging Face Hub.
   - Computes exact live per-tier document, word, character, permissive-row, and script-purity totals.
   - Generates a complete Hugging Face Dataset Card (`README.md`) with YAML Dataset Viewer configs (`default`, `heritage`, `knowledge`, `web_refined`), usage snippets, standard guarantees, and BibTeX citation, then pushes it directly to `Asadbuilds/GanjinaUrdu`.

3. **Unit Tests (`Context/Pipelines/test_tier3_and_card.py`):**
   - Verified quality scoring separation (repetitive junk vs. rich educational Urdu prose), exact & prefix near-deduplication, and Dataset Card YAML/stats/BibTeX generation.

---

## 2. Verification Results

- Executed full test suite (`python3 -m unittest discover -s Context/Pipelines -v`): all tests passed (`0` failures).
- Verified zero secrets, tokens, or local machine paths exist in tracked files.
