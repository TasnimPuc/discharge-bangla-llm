import pytest
import json
from pathlib import Path

from src import checks, notes
from src.config import Config
from src.pipeline import run

EX = Path(__file__).resolve().parents[1] / "examples"

GOOD = """### আপনার কী হয়েছিল
আপনার হার্ট দুর্বল, তাই শরীরে পানি জমেছিল। পটাশিয়াম কম ছিল।
### আপনার ঔষধ
- **Furosemide** — কতটুকু: 40 mg — কখন: দিনে ১ বার, মুখে খাবেন — কেন: শরীরের পানি কমাতে
- **Metoprolol Succinate XL** — কতটুকু: 25 mg — কখন: দিনে ১ বার
- **Potassium Chloride** — কতটুকু: 20 mEq — কখন: দিনে ১ বার
- **Aspirin** — কতটুকু: 81 mg — কখন: দিনে ১ বার
### ফলো-আপ (কবে ডাক্তার দেখাবেন)
১ সপ্তাহ পরে হার্টের ডাক্তার দেখাবেন। ৩ দিন পরে পটাশিয়ামের রক্ত পরীক্ষা করবেন।
### কখন দ্রুত হাসপাতালে যাবেন
বুকে ব্যথা বা শ্বাসকষ্ট হলে সাথে সাথে জরুরি বিভাগে যাবেন।
### অন্যান্য পরামর্শ
প্রতিদিন সকালে ওজন মাপবেন। লবণ দিনে ২ গ্রামের কম খাবেন।"""

BAD_V2 = GOOD.replace("লবণ দিনে ২ গ্রামের কম খাবেন।", "লবণ দিনে ৯৯ গ্রামের কম খাবেন।").replace("- **Aspirin**", "- **Lisinopril** 10 mg\n- **Aspirin**")
BAD = GOOD.replace("- **Aspirin** — কতটুকু: 81 mg — কখন: দিনে ১ বার", "- **Lisinopril** — কতটুকু: 10 mg — কখন: দিনে ১ বার")


def _item():
    return notes.build_input((EX / "synthetic_discharge_1.txt").read_text(), Config())


def test_meds_parsed():
    keys = [m["key"] for m in _item()["meds"]]
    assert keys == ["furosemide", "metoprolol", "potassium chloride", "aspirin"]


def test_one_line_med_list():
    keys = [m["key"] for m in notes.build_input((EX / "synthetic_discharge_2.txt").read_text(), Config())["meds"]]
    assert keys == ["cefpodoxime", "metformin", "insulin glargine", "acetaminophen"]


def test_checks_pass_and_fail():
    it = _item()
    g = checks.evaluate(GOOD, it["source"], it["meds"])
    assert g["passed"], g
    b = checks.evaluate(BAD, it["source"], it["meds"])
    assert b["missing_meds"] == ["Aspirin"] and "lisinopril" in b["unsupported_terms"] and "10" in b["unsupported_numbers"]


class FakeGen:
    """Stands in for the LLM: first pass hallucinates, repair pass is correct."""
    backend = "fake"

    def __init__(self):
        self.calls = 0

    def prompt(self, m):
        return json.dumps(m)

    def n_tokens(self, t):
        return len(t) // 4

    def budget(self):
        return 6000

    def generate(self, msgs, prefix=""):
        """First pass: an invented number (99 g salt) -> repair; repair pass: correct. The model may repeat the
        prefixed heading and also write a (hallucinated) medicine list: both must be handled by assemble()."""
        self.calls += 1
        return [prefix + "<think></think>" + (BAD_V2 if len(m) == 2 else GOOD) for m in msgs]


def _cfg(tmp_path, **kw):
    return Config(demo=True, work_dir=str(tmp_path / "o"), private_dir=str(tmp_path / "p"),
                  local_store=str(tmp_path / "bucket"), **kw)


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_end_to_end_with_repair(tmp_path, mode):
    s = (run if mode == "run" else _steps)(_cfg(tmp_path), gen=FakeGen())
    assert s["first_pass"]["n"] == 2 and s["repaired_share"] > 0 and s["complete"]
    assert (tmp_path / "o" / "summary.json").exists() and (tmp_path / "p" / "human_eval_sheet.csv").exists()
    assert "Automatic faithfulness checks" in (tmp_path / "o" / "report" / "REPORT.md").read_text(encoding="utf-8")


def test_resume_after_stop(tmp_path):
    g = FakeGen()
    s1 = run(_cfg(tmp_path, chunk_size=1, debug_stop_after_chunks=1), gen=g)
    assert s1["done_notes"] == 1 and not s1["complete"]
    calls_after_first = g.calls
    s2 = run(_cfg(tmp_path, chunk_size=1), gen=g)          # same run_name -> only the remaining chunk
    assert s2["done_notes"] == 2 and s2["complete"]
    assert g.calls - calls_after_first == 2                 # 1 chunk: first pass + repair pass
    s3 = run(_cfg(tmp_path, chunk_size=1), gen=g)          # everything done -> no generation
    assert g.calls - calls_after_first == 2 and s3["done_notes"] == 2


def _steps(cfg, **kw):
    """Runs the notebook's step cells (built from src/pipeline.py::run) instead of run()."""
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    return exec_steps(root / "src" / "pipeline.py", cfg, **kw)["result"]


def test_rerun_shows_saved_chunks(tmp_path):
    g = FakeGen()
    run(_cfg(tmp_path, chunk_size=1, debug_stop_after_chunks=1), gen=g)
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "tools"))
    from nbsteps import exec_steps
    ns = exec_steps(_P(__file__).resolve().parents[1] / "src" / "pipeline.py", _cfg(tmp_path, chunk_size=1), gen=g)
    pr = ns["progress"]
    assert len(pr) == 2 and list(pr.source) .count("checkpoint") == 1 and list(pr.source).count("this session") == 1
    assert ns["result"]["complete"]


def test_v2_medicine_section_is_written_by_code():
    from src import prompts
    it = _item()
    llm = "### আপনার কী হয়েছিল\nহার্ট দুর্বল ছিল। [REDACTED] ___\n### আপনার ঔষধ\n- **Lisinopril** 10 mg\n" \
          "### ফলো-আপ (কবে ডাক্তার দেখাবেন)\nডাক্তার দেখাবেন।\n### কখন দ্রুত হাসপাতালে যাবেন\nবুকে ব্যথা হলে।\n" \
          "### অন্যান্য পরামর্শ\nওজন মাপবেন।"
    out = prompts.assemble(llm, it["meds"])
    e = checks.evaluate(out, it["source"], it["meds"])
    assert e["passed"], e                                     # all meds present, no Lisinopril, no placeholders
    assert "Lisinopril" not in out and out.count("###") == 5 and "দিনে ১ বার" in out
    assert [l for l in out.splitlines() if l.startswith("###")] == prompts.HEADINGS


def test_crash_in_repair_keeps_first_pass(tmp_path):
    """Session dies during the repair pass -> rerun loads the saved first pass and only repairs."""
    class CrashOnRepair(FakeGen):
        def __init__(self):
            super().__init__()
            self.first, self.repair = 0, 0

        def generate(self, msgs, prefix=""):
            if len(msgs[0]) == 2:
                self.first += 1
            else:
                self.repair += 1
                if self.repair == 1:
                    raise RuntimeError("CUDA error: an illegal memory access was encountered")
            return super().generate(msgs, prefix)
    g = CrashOnRepair()
    with pytest.raises(RuntimeError, match="illegal memory"):
        run(_cfg(tmp_path, chunk_size=1, debug_stop_after_chunks=None), gen=g)
    first_before = g.first
    s = run(_cfg(tmp_path, chunk_size=1), gen=g)
    assert s["complete"] and s["done_notes"] == 2
    assert g.first - first_before == 1          # the crashed chunk's first pass was NOT repeated (only chunk 2's)
