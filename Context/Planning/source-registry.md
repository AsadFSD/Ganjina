# Ganjina (`Ganjina-Urdu`) — Source & License Registry

This registry tracks every candidate data source for **Ganjina `v1.0`**, its verified license status, permissive-split eligibility, expected noise profile, and execution environment (Local Studio vs. Google Colab Pro streaming).

> **Rule:** No source enters the production pipeline until its license, provenance, and sample quality are audited and its status moves from `Proposed` → `Approved`.

---

## 1. Candidate Sources

| Source | Tier | Content & Preservation Value | License | `is_permissive` | Processing Mode | Known Risks / Cleaning Focus | Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **Urdu Wikisource (`ur.wikisource.org`)** | Tier 1 (`heritage`) | Public-domain classical Urdu books, essays, poetry, and historical texts transcribed by volunteers. | `CC-BY-SA-4.0` / `PD` (per-work check) | Conditional (`PD` works = `true`) | Local / Colab Pro | Wiki markup residue, headers/footers, occasional OCR typos from scanned source pages. | `Ready for Colab Audit` |
| **Internet Archive — Verified Public Domain Urdu** | Tier 1 (`heritage`) | Pre-copyright classical literature, *dastans*, dictionaries, and historical prose. | `Public Domain` (pre-1928 / verified expiry) | `true` | Local / Colab Pro | Heavy Nastaliq OCR errors; must pass strict OCR-garble & script-purity gates (manual sample audit required). | `Proposed` |
| **Open-Curated Urdu Idioms & Proverbs (*Muhawaray* & *Zarb-ul-Amsal*)** | Tier 1 (`heritage`) | Authentic Urdu idioms, proverbs, literal/figurative meanings, and example usage. | `CC0-1.0` / `CC-BY-4.0` / Original Curation | `true` | Local Studio | Duplicate entries across open wordlists; requires careful verification of meaning & orthography. | `Ready for Colab Audit` |
| **Urdu Wikipedia (`urwiki`)** | Tier 2 (`knowledge`) | Largest structured Urdu encyclopedia covering science, history, geography, and biographies. | `CC-BY-SA-4.0` | `false` | Local / Colab Pro | Stub articles (<150 chars), infobox/table remnants, machine-translated stubs from bots. | `Ready for Colab Audit` |
| **Urdu Wikibooks & Wikiquote** | Tier 2 (`knowledge`) | Open educational manuals, study guides, and verified literary quotations. | `CC-BY-SA-4.0` | `false` | Local Studio | Incomplete/sparse pages; filter aggressively by length and coherence. | `Proposed` |
| **Open Public-Domain Government & Academic Urdu Texts** | Tier 2 (`knowledge`) | Official open-access educational textbooks, parliamentary records, and public legal/civic documents (where explicitly public domain / open-licensed). | `Public Domain` / Open Gov License | `true` | Local / Colab Pro | PDF extraction artifacts, mixed English headers, scanned-PDF encoding corruption. | `Proposed` |
| **`HuggingFaceFW/fineweb-2` (`urd_Arab`)** | Tier 3 (`web_refined`) | Largest openly audited multilingual web crawl subset for Urdu Nastaliq. | `ODC-By-1.0` | `true` (underlying web content subject to standard web terms) | Colab Pro Streaming | Residual boilerplate, SEO spam, mixed Arabic/Persian leakage, encoding inconsistencies (`ك/ي/ه`), lack of educational quality grading. | `Proposed` |
| **`uonlp/CulturaX` (`ur`)** | Tier 3 (`web_refined`) | Cleaned mC4 + OSCAR Urdu web corpus with broad domain coverage. | `mC4 / OSCAR` (Mixed research terms; check split policy) | `false` (verify per-upstream) | Colab Pro Streaming | Duplicate overlap with FineWeb-2 (must cross-deduplicate), occasional news-template repetition. | `Proposed` |
| **`allenai/MADLAD-400` (`ur` clean subset)** | Tier 3 (`web_refined`) | Document-level audited CommonCrawl Urdu subset. | `ODC-By-1.0` | `true` | Colab Pro Streaming | Overlapping crawl URLs with FineWeb-2/CulturaX; requires MinHash cross-dedup and quality scoring. | `Proposed` |

---

## 2. Explicit Exclusion Policy (What We Will NEVER Include)

To protect Ganjina's reputation as a legal, ethical, and clean standard:

1. **No Pirated Books or Copyrighted Literature:** Modern copyrighted novels, commercial textbooks, or unauthorized PDFs from shadow libraries are strictly excluded.
2. **No Paywalled or Scraped Commercial News:** We do not scrape private news outlets that forbid dataset redistribution.
3. **No Unconsented Personal Social Media Dumps:** Raw scraped personal chats, private posts, or unredacted user profiles are excluded.
4. **No Unfiltered Synthetic / LLM-Generated Slop:** We do not inflate token counts with machine-translated English prompts or synthetic LLM filler; Ganjina prioritizes *human-authored* Urdu.

---

## 3. Audit & Onboarding Checklist for Any New Source

Before changing a source's status to `Approved`:

1. Verify and document exact license URL and attribution requirements.
2. Inspect at least 25 random raw documents for encoding corruption, machine translation ("translationese"), and boilerplate.
3. Test Ganjina Standard `v1.0` normalizer on a 100-document sample saved in `Context/Samples/` (gitignored if large, small representative snippets tracked).
4. Record the source audit findings in `Context/Records/`.
