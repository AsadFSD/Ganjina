# Ganjina Urdu Text Normalization & Quality Standard (`v1.0`)

**Version:** `1.0.0`  
**Scope:** Nastaliq (Perso-Arabic script) Urdu text (`urd_Arab`)

This specification defines the deterministic normalization, script-purity filtering, PII redaction, quality-scoring rubric, and Parquet schema used across every tier of the **Ganjina** corpus.

---

## 1. Encoding & Invisible Character Hygiene

All documents must be converted to **UTF-8** and normalized using **Unicode NFC** before character mapping.

| Rule | Target Codepoints | Action | Rationale |
| :--- | :--- | :--- | :--- |
| **Byte Order Mark** | `U+FEFF` | Strip all occurrences | Prevents hidden token splits at document boundaries. |
| **Soft Hyphen** | `U+00AD` | Strip all occurrences | Removes invisible line-break artifacts from PDFs/web pages. |
| **Control & Stray Bidi Marks** | `U+0000`–`U+001F` (except `\n`, `\t`), `U+007F`, `U+200E` (LRM), `U+200F` (RLM), `U+202A`–`U+202E`, `U+2066`–`U+2069` | Strip | Removes invisible directional overrides that corrupt tokenizers while keeping natural RTL rendering intact. |
| **Zero-Width Joiner (ZWJ)** | `U+200D` | Strip except valid ligature contexts (collapse duplicates) | Eliminates stray copy-paste joiners. |
| **Zero-Width Non-Joiner (ZWNJ)** | `U+200C` | **Preserve** inside valid Urdu morpheme/compound boundaries (e.g., `می‌ں` / compound joins like `آسمان‌تلے` or `خوب‌صورت`); strip at word start/end or next to whitespace/punctuation; collapse runs `U+200C+` to one | Preserves authentic Urdu word boundaries without allowing invisible-character spam. |
| **Whitespace** | `U+00A0` (NBSP), `U+2000`–`U+200A`, `U+202F`, `U+3000` | Normalize to ASCII space `U+0020`; collapse horizontal runs; normalize `\r\n`/`\r` to `\n`; cap consecutive blank lines at two (`\n\n`) | Ensures uniform spacing and clean paragraph structure. |

*(Note: Compound conventions such as spaced vs. joined forms like `ان شاء اللہ` / `انشاءاللہ` are **not** aggressively rewritten in `v1.0` to avoid altering valid editorial styles; only invisible-character and codepoint inconsistencies are canonicalized.)*

---

## 2. Urdu Script Canonicalization Table

Many digital Urdu texts contain Arabic or Persian Unicode codepoints due to mixed keyboards and OCR engines. Ganjina enforces canonical Urdu codepoints:

| Source Character | Source Codepoint | Canonical Urdu | Target Codepoint | Rule / Notes |
| :--- | :--- | :--- | :--- | :--- |
| Arabic Kaf `ك` | `U+0643` | Urdu Keheh `ک` | `U+06A9` | Always map Arabic Kaf to Urdu Keheh. |
| Arabic Yeh `ي` | `U+064A` | Urdu Yeh `ی` | `U+06CC` | Map Arabic Yeh to Farsi/Urdu Yeh. |
| Alef Maksura `ى` | `U+0649` | Urdu Yeh `ی` | `U+06CC` | Map Alef Maksura in Urdu text to Urdu Yeh. |
| Arabic Yeh w/ Hamza Above `ئ` | `U+0626` | `ئ` | `U+0626` | Preserve (valid Urdu medial/initial hamza-yeh). |
| **Urdu Bari Yeh `ے`** | `U+06D2` | **`ے`** | **`U+06D2`** | **Strictly preserve** — never map `ے` to `ی`. |
| Arabic Heh `ه` | `U+0647` | Urdu Gol Heh `ہ` | `U+06C1` | Map standard Arabic Heh to Urdu Gol Heh. |
| Persian/Ae Heh `ھ` vs `ہ` | `U+06BE` | **`ھ` (Do-Chashmee Heh)** | **`U+06BE`** | **CRITICAL RULE: NEVER collapse `ھ` (`U+06BE`) into `ہ` (`U+06C1`).** `ھ` marks Urdu aspirated consonants (`بھ`, `پھ`, `تھ`, `ٹھ`, `جھ`, `چھ`, `دھ`, `ڈھ`, `کھ`, `گھ`) and carries distinct phonemic meaning. |
| Arabic Teh Marbuta `ة` | `U+0629` | Urdu Teh Marbuta Goal `ۃ` | `U+06C3` | Normalize standalone/final `ة` to `ۃ` (preserving quoted classical Arabic phrases only if marked). |
| Heh with Yeh Above `ۀ` | `U+06C0` | Urdu Heh Goal with Hamza `ۂ` | `U+06C2` | Canonicalize Izafat/Hamza-Heh form to `ۂ`. |
| Presentation Forms (A/B) | `U+FB50`–`U+FDFF`, `U+FE70`–`U+FEFF` | NFKC-equivalent base Urdu letters | Various | Decompose isolated/initial/medial/final glyph presentation forms back to logical base characters. |

### Punctuation & Numerals
- **Full Stop:** Normalize Urdu/Arabic full stop variants (`.` when ending pure Urdu sentences in OCR output only via targeted post-OCR rules; otherwise map `۔` `U+06D4` cleanly and remove stray spaces before `۔`, `،` `U+060C`, `؟` `U+061F`, `؛` `U+061B`).
- **Comma & Question Mark:** Map Latin `,` inside pure Urdu text clauses or Arabic `،` consistently to Urdu comma `،` (`U+060C`) and `?` inside pure Urdu sentences to `؟` (`U+061F`) when flanked by Urdu script.
- **Digits:** Keep ASCII digits (`0–9`) and Eastern Arabic-Indic / Extended Urdu digits (`۰–۹`, `U+06F0`–`U+06F9`) intact in prose, while normalizing broken Arabic-Indic digits (`٠–٩`, `U+0660`–`U+0669`) to Urdu Extended digits (`۰–۹`) in Tier 1/2 literary/historical texts if mixed within the same number.

### Diacritics (*Aerab*) Policy
- **Stored `text`:**
  - **Tier 1 (Heritage):** **Preserve** authentic diacritics (`U+064B`–`U+0652`, `U+0670`) because vowelization in poetry, classical prose, and idioms prevents ambiguity.
  - **Tier 2 & Tier 3:** Preserve legitimate minimal *aerab* (e.g., *tanween* `ً` in `تقریباً`, `فوراً`), while stripping corrupted/stacked diacritic spam (>2 consecutive combining marks on one base character).
- **Deduplication Key:** Always compute `dedup_hash` on a **diacritic-stripped, punctuation-stripped, whitespace-collapsed** version of the canonical text so near-identical vocalized and unvocalized copies are caught.

---

## 3. Language & Script Purity Filters

To prevent Arabic, Persian, Sindhi, Pashto, or Latin-heavy garbage from polluting the corpus:

1. **Script Purity Score (`script_purity`):**
   - Computed as: `(count of Urdu Perso-Arabic letters) / (count of all alphabetic characters in document)`.
   - **Threshold:** `script_purity >= 0.80` for general inclusion (allowing legitimate inline English technical terms, citations, or proper nouns in Tier 2/3), and `>= 0.92` for Tier 1 Heritage prose.
2. **Urdu vs. Arabic/Persian Discrimination:**
   - Reject documents that match Arabic/Persian language ID (`FastText` / `GlotLID` not `urd_Arab`) or exhibit high frequencies of non-Urdu-distinctive Arabic/Persian function tokens without Urdu postpositions (`کا`, `کی`, `کے`, `میں`, `ہے`, `ہیں`, `اور`, `کو`, `سے`, `پر`, `نے`).
   - Flag documents containing >5% non-Urdu Perso-Arabic letters (such as Pashto `ټ`, `ډ`, `ړ`, `ږ` or Sindhi `ٻ`, `ڀ`, `ڄ`, `ڇ`) unless part of a named linguistic example.
3. **Boilerplate, Spam & Minimum Length:**
   - Strip navigation bars, cookie banners, "Read more / مزید پڑھیں" footers, share-button lists, and repeated URL/SEO keyword blocks.
   - Enforce minimum length: `>= 150` characters (or `>= 30` words) for standalone prose documents; structured Tier 1 items (proverbs/idioms with meanings, couplets with attribution) have explicit schema fields and may be shorter when curated.
   - Reject documents where repeated lines exceed 30% of total lines or single n-gram repetition exceeds standard Gopher/FineWeb thresholds.

---

## 4. PII Redaction Rules

Before any shard is uploaded to Hugging Face, apply regex-based redaction across Tier 2 and Tier 3 (and modern Tier 1 sources):

| PII Type | Pattern / Scope | Replacement Token |
| :--- | :--- | :--- |
| Email Addresses | Standard RFC-like email regex | `[EMAIL]` |
| Phone Numbers | Pakistani (`+92`, `03xx-xxxxxxx`) & international phone patterns | `[PHONE]` |
| National ID (CNIC) | 13-digit hyphenated pattern `\b\d{5}-\d{7}-\d\b` | `[CNIC]` |
| IPv4 Addresses | Public dotted-quad IPs (excluding version numbers like `1.0.0`) | `[IP]` |

*(Historical public-domain authors and named public figures in encyclopedia/literary texts are **not** redacted.)*

---

## 5. Quality Scoring Rubric (`quality_score`: `0`–`5`)

Every Tier 3 document (and audited Tier 1/2 sample) receives an integer quality score from `0` to `5` modeled after the *FineWeb-Edu* educational/linguistic rubric, tailored for Urdu:

| Score | Label | Criteria |
| :---: | :--- | :--- |
| **`0`** | **Unusable / Junk** | Garbled OCR, broken encoding, pure SEO spam, link farms, navigation menus, or non-Urdu text. *(Excluded from release.)* |
| **`1`** | **Low Quality / Noisy** | Broken machine-translated "translationese", incoherent fragments, heavy clickbait, or pervasive grammatical errors. *(Excluded from default splits.)* |
| **`2`** | **Basic Web Text** | Readable everyday Urdu (news blurbs, short forum posts, routine notices) with limited depth or slight boilerplate. |
| **`3`** | **Clean Informative Urdu** | Well-formed, grammatically sound Urdu articles, essays, or reference entries with clear topic structure. |
| **`4`** | **High-Quality Educational / Literary** | Rich, cohesive Urdu with strong vocabulary, clear explanations, textbook/academic value, or polished prose. |
| **`5`** | **Exemplary Standard** | Outstanding classical/modern literature, deep scholarly/STEM exposition, or authoritative reference writing worthy of serving as a language benchmark. |

---

## 6. Unified Parquet Schema (`v1.0`)

Every shard across all tiers adheres to a single, strongly typed Apache Arrow / Parquet schema:

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Deterministic unique ID (`ganjina-<tier>-<sha256_prefix>`). |
| `text` | `string` | Canonicalized Nastaliq Urdu text following Section 1–4. |
| `tier` | `string` | One of `heritage`, `knowledge`, `web_refined`. |
| `register` | `string` | Linguistic register: `literary`, `poetry`, `idiom`, `encyclopedic`, `educational`, `news`, `web_prose`, `civic`. |
| `domain` | `string` | Broad topic domain (`literature`, `science`, `history`, `culture`, `general`, `society`, etc.). |
| `era` | `string` | `classical` (pre-1947), `modern` (1947–present), or `unknown`. |
| `source` | `string` | Upstream source identifier (matching `Context/Planning/source-registry.md`). |
| `license` | `string` | SPDX or explicit license string (`PD`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, etc.). |
| `is_permissive` | `bool` | `true` only for verified `PD`, `CC0`, `CC-BY`, or equivalent permissive licenses. |
| `script_purity` | `float32` | Ratio (`0.0`–`1.0`) of Urdu Perso-Arabic letters to all alphabetic characters. |
| `quality_score` | `int8` | Rubric quality score (`0`–`5`; `-1` if awaiting Tier 3 scoring). |
| `char_count` | `int32` | Character count of canonical `text`. |
| `word_count` | `int32` | Whitespace-delimited word count of canonical `text`. |
| `dedup_hash` | `string` | SHA-256 hex digest of the diacritic-stripped, punctuation-stripped normalization key. |
| `standard_version` | `string` | Spec version applied (e.g., `"1.0.0"`). |
| `ingested_at` | `string` | UTC ISO-8601 date of processing (`YYYY-MM-DD`). |
