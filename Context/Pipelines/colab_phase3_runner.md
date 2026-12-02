# Google Colab Pro Runner — Phase 3 (Tier 1 & Tier 2 Curation)

Run these 4 cells in order inside a **Google Colab Pro** notebook to stream Urdu Wikimedia corpora, audit pass rates, and push compressed Parquet shards directly to `Asadbuilds/GanjinaUrdu`.

> **Security Note:** Never paste your Hugging Face token into any notebook cell or file. Load it strictly from **Colab Secrets (`HF_TOKEN`)** or via `notebook_login()`.

---

## Cell 1 — Clone Repository & Install Lightweight Dependencies

```python
!rm -rf /content/Ganjina
!git clone https://github.com/AsadFSD/Ganjina.git /content/Ganjina
!pip install -q datasets pyarrow huggingface_hub
%cd /content/Ganjina
```

---

## Cell 2 — Load `HF_TOKEN` Safely from Colab Secrets

```python
import os

try:
    from google.colab import userdata
    token = userdata.get("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        print("HF_TOKEN loaded securely from Colab Secrets.")
    else:
        raise ValueError("Empty HF_TOKEN secret")
except Exception:
    from huggingface_hub import notebook_login
    notebook_login()
    from huggingface_hub import get_token
    os.environ["HF_TOKEN"] = get_token()
    print("Authenticated via notebook_login().")
```

---

## Cell 3 — Dry-Run Audit (`--max-docs 500`) Before Uploading

Inspect pass rates, stub filtering, and purity metrics before writing or uploading full shards:

```python
!python3 Context/Pipelines/curate_tier1_tier2.py \
  --source urwikisource \
  --max-docs 500 \
  --dry-run

!python3 Context/Pipelines/curate_tier1_tier2.py \
  --source urwiki \
  --max-docs 500 \
  --dry-run
```

---

## Cell 4 — Curate Full Tier 1 & Tier 2 and Push Parquet Shards to Hugging Face

```python
# 1. Tier 1 — Permissive CC0 Urdu Idioms & Proverbs Seed
!python3 Context/Pipelines/curate_tier1_tier2.py \
  --source local_json \
  --input-file Context/Samples/tier1_urdu_idioms_seed.json \
  --output-dir /content/ganjina_out/tier1 \
  --push-to-hub \
  --repo-id Asadbuilds/GanjinaUrdu

# 2. Tier 1 — Urdu Wikisource (Heritage Literature)
!python3 Context/Pipelines/curate_tier1_tier2.py \
  --source urwikisource \
  --output-dir /content/ganjina_out/tier1 \
  --push-to-hub \
  --repo-id Asadbuilds/GanjinaUrdu

# 3. Tier 2 — Urdu Wikipedia (Knowledge)
!python3 Context/Pipelines/curate_tier1_tier2.py \
  --source urwiki \
  --output-dir /content/ganjina_out/tier2 \
  --push-to-hub \
  --repo-id Asadbuilds/GanjinaUrdu
```
