# Record 001 — Project Charter, Naming, and Phase 1 Foundation Setup

**Date:** 2026-12-03  
**Phase:** Phase 1 (Foundation & Standard Specification)  
**Status:** Completed

---

## 1. Summary of Decisions

Following the goals and SOPs defined in `Context/context.txt`, we established the foundation for our Urdu AI and language-preservation dataset project:

1. **Project Name Chosen: `Ganjina` (`Ganjina-Urdu` / گنجینہ)**
   - Meaning *"Treasure House"*, the name reflects both a large-scale AI training corpus and an archive dedicated to preserving the Urdu language.
   - Checked against existing Urdu NLP releases (such as *Alif*, *Qalb*, *Qalam*, *UrduMMLU*, *UrduBench*) so the brand remains distinct.

2. **Strategy to Make Ganjina a Recognized Standard**
   - Instead of uploading a raw web scrape, Ganjina combines a **3-tier curated Nastaliq Urdu corpus** with an **open normalization and quality standard (`v1.0`)**:
     - **Tier 1 (`heritage`):** Public-domain classical prose, poetry, and curated idioms (*muhawaray*) & proverbs (*zarb-ul-amsal*).
     - **Tier 2 (`knowledge`):** Cleaned Urdu Wikipedia, Wikisource, Wikibooks, and open educational/public-domain documents.
     - **Tier 3 (`web_refined`):** Multi-billion-token open web Urdu text cleaned, deduplicated, PII-redacted, and quality-scored (`0–5`) on GPU.
   - Includes a verified **Permissive-Only Split** (`is_permissive = true`) so companies and researchers can train safely without licensing ambiguity.

3. **Hardware-Aware Architecture (Local Studio + Colab Pro + Hugging Face)**
   - The local machine has limited CPU/RAM and ~15 GB free disk space, while we have access to **Google Colab Pro**.
   - Therefore:
     - **Local Machine:** Used only for standards, lean Python scripts, small sample audits, Tier 1 heritage curation, and documentation.
     - **Colab Pro:** Handles heavy streaming, fuzzy deduplication, and GPU quality scoring without touching local disk.
     - **Hugging Face Hub:** Receives compressed, schema-validated Parquet shards directly from Colab Pro.

---

## 2. What Was Created in Phase 1

1. **Repository & Secret Safety (`.gitignore` + Git `main` branch):**
   - Initialized a clean Git repository (`main` branch).
   - Configured `.gitignore` to block secret files (`.env`, `*token*`, `*secret*`, `.netrc`), large data/model files (`*.parquet`, `*.jsonl`, `*.bin`, `data/`), and local editor/Python clutter.
2. **Organized Workspace (`Context/` Subfolders):**
   - `Context/Planning/` — Charter and source registry.
   - `Context/Standards/` — Linguistic normalization, filtering, and Parquet schema specifications.
   - `Context/Pipelines/` — Reserved for lean curation scripts (Phase 2+).
   - `Context/Samples/` — Reserved for small auditable before/after test snippets.
   - `Context/Release/` — Reserved for the Hugging Face Dataset Card and publication write-up.
   - `Context/Records/` — Chronological human-readable logs (this folder).
3. **Foundation Documents Written:**
   - `Context/Planning/project-charter.md` — Project goals, 3-tier architecture, permissive split policy, compute workflow, and 5-phase roadmap.
   - `Context/Standards/urdu-text-standard-v1.md` — Exact Unicode mapping rules (including preserving `ے` and keeping Do-Chashmee Heh `ھ` distinct from Gol Heh `ہ`), ZWNJ handling, purity thresholds, PII redaction, 0–5 quality rubric, and Parquet schema.
   - `Context/Planning/source-registry.md` — Candidate sources, licenses, cleaning risks, and ethical exclusion rules.

---

## 3. Next Step (Pending Approval per SOP #2)

- **Phase 2 — Build & Audit the `v1.0` Normalizer Prototype:**
  - Implement a clean, lightweight Python normalizer and script-purity/PII filter in `Context/Pipelines/` matching `Context/Standards/urdu-text-standard-v1.md`.
  - Test it on a small set of real messy Urdu examples (mixed Arabic/Persian codepoints, broken ZWNJ, aspirated letters `بھ/کھ`, OCR noise, and PII strings) in `Context/Samples/` and inspect every before/after result manually.
