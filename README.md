# Discharge Summary → Bangla Patient Instructions (Local LLM)

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Turns MIMIC-IV-Note discharge summaries into simple **Bangla** instructions for patients: what happened,
which medicines to take and when, when to follow up, and when to come back urgently. It uses a **locally
run** 8B LLM (Qwen3-8B by default, or Llama-3.1-8B). Bangla is a low-resource language for clinical text
simplification, and **hallucination is measured automatically** rather than assumed away.

## Pipeline
1. **BigQuery** pulls *every* discharge summary that has a medication list, in one scan. The corpus is
   split into 64 shards in the private bucket, so later sessions never query BigQuery again.
2. **Section parser** keeps only diagnosis, hospital course (truncated), discharge medications,
   instructions and follow-up. `___` PHI placeholders become `[REDACTED]`.
3. **Medicine section written by code, not by the LLM** (safety-critical): the numbered discharge-medication list
   is parsed (one-line lists, salts like *Potassium Chloride*, insulins). Each medicine is listed with its exact
   English name and the original dose/timing, and timing codes are translated by a fixed glossary
   (PO → মুখে খাবেন, BID → দিনে ২ বার, Q6H → প্রতি ৬ ঘণ্টা পর পর …). No medicine can be invented or dropped.
4. **Generation**: the local LLM writes only the four explanation sections (what happened, follow-up, warning signs,
   other advice). The answer is pre-filled with the first heading to lock the format, and outputs are short
   (~200 words), so they are not cut off. Batches are sized from free GPU memory (KV-cache budget), so long
   prompts never run out of memory.
5. **Automatic faithfulness checks** on every output:
   - **medication recall**: is every discharge medicine present?
   - **unsupported English terms**: possible invented drugs or tests not in the summary;
   - **unsupported numbers**: doses or values not in the summary (Bangla digits are normalised);
   - Bangla-script ratio, required headings, and PHI-placeholder leaks.
6. **Self-repair pass**: outputs that fail a check are regenerated once with the exact problems listed.
   The repair is kept only if it is no worse on the hard checks. Metrics are reported **before and after** repair.
7. A **human evaluation sheet** (accuracy, completeness, readability, harmful error) for a physician
   rater is written to private GCS.

## Run on Kaggle
1. Import `notebooks/kaggle_run.ipynb`. Set GPU **T4 x2**, Internet On, **Private**.
2. Add-ons → Google Cloud Services → BigQuery + Cloud Storage. For Llama, add the `HF_TOKEN` secret.
3. Set `project_id`. The private bucket `<project_id>-mimic-ckpt` is auto-created. Run `demo=True` once,
   then `demo=False`. The default `n_notes=None` processes the **full corpus**.

### Resume
Each chunk of 64 notes is written to `gs://<bucket>/discharge-bangla/ckpt/<run_name>/<shard>/` as soon as
it finishes. A finished shard gets a `_DONE` marker. The session stops cleanly at `max_runtime_hours=11.3`.
**Run All again with the same `run_name`** and it skips every finished chunk, so a crash costs at most
one chunk. Use *Save Version → Save & Run All* to run in the background.

**Full-corpus cost (rough estimate):** about 7–14k notes per 11 h session on 2×T4, i.e. tens of sessions
in total. Kaggle's weekly GPU quota is the bottleneck. Set `n_notes=1000` for a quick sample run under a
separate `run_name`. `summary.json` always aggregates everything finished so far across sessions.

## Outputs
| path | content | shareable? |
|---|---|---|
| `runs/<run_name>/results/summary.json`, `figures/` | aggregate check metrics before/after repair | yes |
| `ckpt/<run_name>/**/chunk_*.jsonl`, `notes/` | source sections + generated Bangla text, corpus shards | **never** (patient-level) |
| `runs/<run_name>/private/human_eval_sheet.csv` | sheet for the physician rater | only to a rater with PhysioNet access |

No model is trained, so there are no weights to upload. The base model comes from Hugging Face.

## Results
After a run, the notebook builds `report/REPORT.md` with figures. It holds aggregate numbers only,
with small cells suppressed, and is zipped as `results_for_github.zip`. Unzip it into this repo as
`results/` and commit it. The full report is in **[results/REPORT.md](results/REPORT.md)**.

## Local / CI
```bash
python -m pytest -q             # parser, checks and pipeline with a fake LLM (no GPU, no data)
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing src/
```

## Data use
Code only. Each user needs their own PhysioNet credentialed access to MIMIC-IV-Note. Do not send notes
to external LLM APIs, and do not commit notes or generated outputs from real notes.
