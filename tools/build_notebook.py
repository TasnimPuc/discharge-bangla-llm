"""Builds notebooks/kaggle_run.ipynb from src/ + examples/ (self-contained, no drift).
Run:  python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Discharge Summary → Bangla Patient Instructions (local LLM, MIMIC-IV-Note, Kaggle)

**Before Run All**
1. Settings → Accelerator **GPU T4 x2** · Internet **On** · keep this notebook **Private**.
2. Add-ons → **Google Cloud Services** → attach your linked account, tick **BigQuery** and **Cloud Storage**.
3. (Only for gated models like Llama) Add-ons → Secrets → add `HF_TOKEN`.
4. Fill `project_id`. A private bucket `<project_id>-mimic-ckpt` is created automatically (public access blocked).
   First try `demo=True` (synthetic notes, ~10 min incl. install), then `demo=False`.

The LLM runs **locally on the Kaggle GPUs** — no text is sent to any external API (PhysioNet DUA).
**Full corpus + resume:** the whole eligible MIMIC-IV-Note corpus is pulled once (one BigQuery scan) and split into
64 shards in the bucket. Every chunk of 64 notes is checkpointed. The run stops cleanly at `max_runtime_hours`
(11.3 h, under Kaggle's 12 h limit). If the session dies or stops, **Run All again with the same `run_name`**:
finished chunks/shards are skipped and at most one chunk is redone. Tip: use *Save Version → Save & Run All*
so it runs in the background. `/kaggle/working` only gets aggregate metrics and figures."""

INSTALL = """import os; os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation
# Kaggle now runs Python 3.13: vLLM builds that support T4 need Python <3.13, so generation uses
# Hugging Face transformers (big batches, both GPUs). Nothing to install for the LLM itself.
!pip install -q google-cloud-bigquery-storage db-dtypes 2>&1 | tail -1
import importlib.metadata as md, torch, sys
print("python", sys.version.split()[0], {p: md.version(p) for p in ("torch", "transformers")}, "| GPUs:", torch.cuda.device_count())"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

cfg = Config(
    project_id="mimic-cxr-training",    # <-- GCP project linked in Kaggle
    bucket="",                          # empty = auto-create private "<project_id>-mimic-ckpt"
    demo=False,                         # True = synthetic examples only (no BigQuery)
    n_notes=1000,                       # 1000 = the plan's target (~a few hours). None = FULL corpus (months on Kaggle!)
    model_id="Qwen/Qwen3-4B",           # 2 parallel copies on 2xT4 (fast). "Qwen/Qwen3-8B" = better but ~4x slower
    run_name="qwen3-4b",                # new model -> new run name (prompt version v2 is added automatically)
    backend="hf",                       # hf works on Kaggle's Python 3.13
)"""

CHECK = """# pre-flight: both must say OK (otherwise follow the printed fix)
from src.gcp import check_access
check_access(cfg.project_id, ["mimiciv_note.discharge"])"""


SHOW = """# Full results report (aggregate only -> safe for GitHub)
import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")):
    display(Image(f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Download /kaggle/working/results_for_github.zip (Output tab) -> unzip into the repo as results/")"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/examples")]
    for f in sorted((ROOT / "src").glob("*.py")):
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/src/{f.name}\n" + (f.read_text() or "# package\n")))
    for f in sorted((ROOT / "examples").glob("*.txt")):
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/examples/{f.name}\n" + f.read_text()))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    cells += [nbf.v4.new_markdown_cell("### Pre-flight check\nEverything should say OK."), nbf.v4.new_code_cell(CHECK)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    out = ROOT / "notebooks" / "kaggle_run.ipynb"
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
