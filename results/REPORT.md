# Results — Discharge Summary → Bangla Patient Instructions

*MIMIC-IV-Note discharge summaries · model `Qwen/Qwen3-4B` (local, backend `None`) · aggregate metrics only.*

| | |
|---|---|
| Notes processed | 1,000 (complete) |
| Medicines per note (mean) | 9.9 |
| Outputs that went through self-repair | 55.0% |
| Notes whose hospital course was shortened to fit the context | 0.0% |

## Automatic faithfulness checks
| Check | First pass | After self-repair |
|---|---|---|
| All checks passed | 0.256 | 0.339 |
| Medication recall (mean) | 0.995 | 0.995 |
| Notes with every medicine present | 0.949 | 0.949 |
| Notes with an unsupported English term ↓ | 0.020 | 0.017 |
| Notes with an unsupported number ↓ | 0.015 | 0.005 |
| Notes missing a required heading ↓ | 0.531 | 0.397 |
| PHI placeholder leaked ↓ | 0.411 | 0.411 |
| Bangla-script ratio (mean) | 0.746 | 0.745 |
| Output length (median chars) | 1,472 | 1,466 |

![Checks before/after repair](figures/checks_before_after.png)
![Medication recall](figures/med_recall_hist.png)

**How the checks work:** medicine names must stay in English letters. Every discharge medicine must appear.
Any English term or clinically meaningful number in the output that is not in the source summary is
flagged as a possible hallucination. Outputs that fail any check get one repair pass that lists the exact problems.

---
Last session runtime: 0.02 min.
