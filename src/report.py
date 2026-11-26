"""GitHub-ready report (aggregate metrics only; real notes/outputs are never included).
Output: <work_dir>/report/REPORT.md + report/figures -> copy into the repo as results/."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROWS = [("pass_rate", "All checks passed"), ("med_recall_mean", "Medication recall (mean)"),
        ("all_meds_present", "Notes with every medicine present"),
        ("any_unsupported_term", "Notes with an unsupported English term ↓"),
        ("any_unsupported_number", "Notes with an unsupported number ↓"),
        ("missing_headings", "Notes missing a required heading ↓"),
        ("placeholder_leak", "PHI placeholder leaked ↓"), ("bangla_ratio_mean", "Bangla-script ratio (mean)"),
        ("out_chars_median", "Output length (median chars)")]


def _f(v):
    if v is None:
        return "–"
    return f"{v:,.0f}" if v > 2 else f"{v:.3f}"


def build(work_dir, demo_examples=None) -> str:
    out = Path(work_dir)
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    cfg = s["config"]
    tbl = ["| Check | First pass | After self-repair |", "|---|---|---|"]
    tbl += [f"| {name} | {_f(s['first_pass'][k])} | {_f(s['final'][k])} |" for k, name in ROWS]
    status = "complete" if s.get("complete") else "in progress (resumable)"
    md = f"""# Results — Discharge Summary → Bangla Patient Instructions

*{'Synthetic demo notes' if cfg['demo'] else 'MIMIC-IV-Note discharge summaries'} · model `{cfg['model_id']}` (local, backend `{s.get('backend')}`) · aggregate metrics only.*

| | |
|---|---|
| Notes processed | {s['done_notes']:,}{' / ' + format(s['total_notes'], ',') if s.get('total_notes') else ''} ({status}) |
| Medicines per note (mean) | {s['meds_per_note_mean']:.1f} |
| Outputs that went through self-repair | {s['repaired_share']:.1%} |
| Notes whose hospital course was shortened to fit the context | {s['truncated_course_share']:.1%} |

## Automatic faithfulness checks
{chr(10).join(tbl)}

![Checks before/after repair](figures/checks_before_after.png)
![Medication recall](figures/med_recall_hist.png)

**How the checks work:** medicine names must stay in English letters. Every discharge medicine must appear.
Any English term or clinically meaningful number in the output that is not in the source summary is
flagged as a possible hallucination. Outputs that fail any check get one repair pass that lists the exact problems.
"""
    if demo_examples:
        md += "\n## Example output (synthetic note, not a real patient)\n"
        for r in demo_examples[:1]:
            md += f"\n```text\n{r['output_final']}\n```\n"
    md += f"\n---\nLast session runtime: {s['session_runtime_min']} min.\n"
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
    return md
