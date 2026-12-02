# Ganjina (`Ganjina-Urdu` / گنجینہ) — Project Charter

## 1. Mission & Identity

**Ganjina** (*گنجینہ* — "Treasure House") is an open-source, quality-standardized **Urdu language corpus and linguistic specification** built for two equal purposes:

1. **AI Training Readiness:** Provide a clean, deduplicated, license-verified, multi-billion-token Nastaliq (Perso-Arabic script) dataset on Hugging Face that AI researchers and organizations can use directly for pre-training, continued pre-training, and alignment.
2. **Language Preservation:** Preserve classical literature, historical prose, poetry, idioms (*muhawaray*), proverbs (*zarb-ul-amsal*), and formal/educational Urdu before low-quality web scrapes and machine-translated text erode the language's authentic digital footprint.

Rather than releasing another uncurated text dump, **Ganjina** pairs the corpus with an **open, reproducible Urdu Text Normalization & Quality Standard (`v1.0`)**, rich per-document metadata, and an auditable **Permissive-Only Split**.

---

## 2. Core Goals (Aligned with `Context/context.txt`)

| Goal | How Ganjina Achieves It |
| :--- | :--- |
| **Wide Recognition as a Standard** | Publish a deterministic Urdu normalization spec, transparent data-audit metrics (noise & token-fertility reductions), an exemplary Hugging Face Dataset Card, and a citable technical report (Zenodo DOI / arXiv). |
| **AI-Training Scale** | Target 500M–2B+ clean Nastaliq Urdu tokens in `v1.0` across curated tiers, stored in streaming-friendly Parquet shards on Hugging Face Hub. |
| **Uniqueness & Preservation** | Elevate verified public-domain heritage literature, idioms, proverbs, and educational prose alongside quality-scored web text—countering news and "translationese" bias. |
| **Legal & Commercial Usability** | Tag every document with its exact license and provenance, and maintain a strict **Permissive-Only Split** (CC0 / CC-BY / Public Domain). |

---

## 3. Three-Tier Corpus Architecture

Ganjina `v1.0` organizes Nastaliq Urdu text into three distinct, composable quality tiers:

### Tier 1 — Heritage & Preservation (`heritage`)
- **Scope:** Public-domain classical Urdu literature, essays, *dastans*, historical prose, classical/modern public-domain poetry, and curated Urdu idioms (*muhawaray*) & proverbs (*zarb-ul-amsal*) with usage context.
- **Purpose:** Preserves authentic syntax, rich vocabulary, and literary registers underrepresented in modern web scrapes.
- **Diacritic Policy:** Preserves authentic *aerab* (diacritics) in the stored text while generating stripped keys for deduplication.

### Tier 2 — Knowledge & Educational (`knowledge`)
- **Scope:** Strictly cleaned Urdu Wikipedia, Wikisource, Wikibooks, open textbooks, and verified public-domain/open-license educational, scientific, and civic documents.
- **Purpose:** Anchors factual reasoning, structured explanations, and technical/STEM Urdu terminology.

### Tier 3 — Refined Open Web (`web_refined`)
- **Scope:** Large-scale Urdu web corpora (re-curated from open web datasets such as FineWeb-2, CulturaX, and MADLAD-400 subsets) processed through Ganjina's canonicalizer, script-purity filter, fuzzy deduplication, PII redaction, and **GPU quality scoring (0–5)**.
- **Purpose:** Supplies the multi-billion-token scale needed for modern LLM training without raw web noise, encoding corruption, or boilerplate.

---

## 4. Permissive-Only Split Policy

Many open datasets mix CC-BY-SA, ambiguous web text, and public-domain works without distinction, creating legal uncertainty for commercial model builders.

- Every row in Ganjina carries explicit `source`, `license`, and `is_permissive` (`bool`) fields.
- **`is_permissive = true`** is restricted strictly to verified **Public Domain (`PD`)**, **CC0**, **CC-BY**, and **MIT/Apache-compatible** text.
- Share-alike (`CC-BY-SA`, such as Wikimedia) and general open-web research subsets remain cleanly labeled in the full corpus so users can choose either the **Full Corpus** or the **Permissive-Only Split** with one filter.

---

## 5. Execution & Compute Strategy (Local Studio + Colab Pro + Hugging Face)

This project is designed to operate efficiently without heavy local hardware:

1. **Local Studio (Repo & Standards):**
   - Lightweight design, standard specification, lean Python pipeline development, small-sample auditing (`Context/Samples/`), Tier 1 heritage curation, and Markdown record keeping (`Context/Records/`).
   - No multi-gigabyte raw dumps or model weights are stored locally.
2. **Google Colab Pro (Cloud Processing):**
   - High-RAM and GPU runtimes stream open corpora directly from upstream sources, apply Ganjina's canonicalization and MinHash deduplication, run FineWeb-Edu–style neural quality scoring (0–5), and write compressed Parquet shards.
   - Jobs are designed to checkpoint per shard so runtime resets never lose progress.
3. **Hugging Face Hub (Storage & Distribution):**
   - Cleaned, schema-validated Parquet shards are pushed directly from Colab Pro to the Ganjina dataset repository on Hugging Face, enabling zero-copy streaming and immediate dataset viewer inspection.

---

## 6. Security & Secret Hygiene Policy

1. **Zero Secrets in Git:** API tokens, `.env` files, credential files, and personal local machine paths must never be committed to this repository. `.gitignore` blocks common secret and artifact patterns by default.
2. **Colab Secrets Only:** Hugging Face write tokens are stored exclusively in Google Colab Secrets (`HF_TOKEN`) using fine-grained permissions scoped only to the target dataset repository.
3. **PII Redaction:** Automated redaction removes email addresses, phone numbers, and national ID patterns (e.g., Pakistani CNIC formats) from web and public documents before shards are published.
4. **Provenance & Exclusion:** No pirated books, paywalled news scraping, or unconsented private social media dumps are permitted.

---

## 7. Five-Phase Roadmap

1. **Phase 1 — Foundation & Standard Spec (Current):** Initialize repository structure, secret hygiene, Project Charter, Urdu Text Standard v1.0, Source Registry, and Record `001`.
2. **Phase 2 — Normalizer Prototype & Sample Audit:** Implement the lightweight Python normalizer and purity/PII filters in `Context/Pipelines/`, test on real messy Urdu samples in `Context/Samples/`, and inspect before/after diffs manually.
3. **Phase 3 — Tier 1 & Tier 2 Curation:** Build and verify the Heritage (`Tier 1`) and Knowledge/Educational (`Tier 2`) pipelines, producing clean baseline splits and audit metrics.
4. **Phase 4 — Tier 3 Colab Pro Scale-Up:** Stream open web Urdu corpora in Colab Pro, run exact + fuzzy deduplication and GPU quality scoring (0–5), and push versioned Parquet shards directly to Hugging Face.
5. **Phase 5 — Release & Recognition Launch:** Finalize the Hugging Face Dataset Card, compute tokenizer-fertility & quality-audit benchmarks, publish reproducible pipeline scripts on GitHub, and release a citable technical report / Zenodo DOI.
