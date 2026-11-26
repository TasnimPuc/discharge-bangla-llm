"""Discharge summary -> Bangla patient instructions with a local LLM + automatic faithfulness checks.

Resume design (Kaggle sessions can die at any time):
  notes/<tag>/shard_XXX.parquet           corpus split once (one BigQuery scan)
  ckpt/<run>/<shard>/chunk_YYYYY.jsonl    full records (private)      <- written after every chunk
  ckpt/<run>/<shard>/metrics_YYYYY.jsonl  checks only (no text)
  ckpt/<run>/<shard>/_DONE                shard finished
Re-running with the same run_name skips every finished chunk/shard -> at most one chunk is redone.
"""
from __future__ import annotations

import copy
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import checks, notes, prompts
from .config import Config
from .store import LocalStore, make_store

log = logging.getLogger("dsb")
REPO = Path(__file__).resolve().parents[1]


def _setup(cfg):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out, priv = Path(cfg.work_dir), Path(cfg.private_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    return out, priv


def _demo_shards(cfg, store):
    files = sorted((REPO / "examples").glob("synthetic_discharge*.txt"))
    df = pd.DataFrame({"note_id": [f.stem for f in files], "subject_id": 0, "hadm_id": 0,
                       "text": [f.read_text() for f in files]})
    loc = Path(cfg.private_dir) / "notes" / "demo" / "shard_000.parquet"
    loc.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(loc, index=False)
    store.put(loc, "notes/demo/shard_000.parquet")
    return ["demo/shard_000"]


def _fit(gen, text, cfg):
    """Shrink the hospital-course section until the prompt fits the context window."""
    c = copy.copy(cfg)
    for course in (cfg.course_chars, 1500, 600, 0):
        c.course_chars = course
        item = notes.build_input(text, c)
        if gen.n_tokens(gen.prompt(prompts.messages_v2(item["source"]))) <= gen.budget():
            item["course_chars"] = course
            return item
    c.input_chars = cfg.input_chars // 2
    item = notes.build_input(text, c)
    item["course_chars"] = 0
    return item


def _process_chunk(gen, chunk: pd.DataFrame, cfg, raw=None, save_raw=None) -> list[dict]:
    """LLM writes 4 explanation sections; the medicine section is built from the summary by code (prompts v2).
    raw = first-pass outputs restored from the bucket (a crash during the repair pass does not lose them)."""
    items = [_fit(gen, t, cfg) for t in chunk.text]
    if raw is None or len(raw) != len(items):
        raw = gen.generate([prompts.messages_v2(i["source"]) for i in items], prefix=prompts.PREFIX)
        if save_raw:
            save_raw(raw)
    drafts = [prompts.assemble(checks.strip_think(o), i["meds"]) for o, i in zip(raw, items)]
    ev1 = [checks.evaluate(d, i["source"], i["meds"], cfg.min_bangla_ratio) for d, i in zip(drafts, items)]
    final, evf, rep = list(drafts), list(ev1), [False] * len(items)

    def needs_repair(e):
        hard = e["unsupported_numbers"] or e["missing_headings"] or e["low_bangla"] or e["empty"]
        return bool(hard) or len(e["unsupported_terms"]) >= cfg.repair_min_unsupported_terms
    reasons = {k: sum(bool(e[k]) for e in ev1) for k in
               ("missing_meds", "unsupported_numbers", "unsupported_terms", "missing_headings", "low_bangla",
                "placeholder_leak")}
    log.info("first-pass failures in this chunk (%d notes): %s", len(items), reasons)
    bad = [k for k, e in enumerate(ev1) if needs_repair(e)] if cfg.repair else []
    if bad:
        fixed = gen.generate([prompts.repair_messages_v2(items[k]["source"], prompts.llm_part(drafts[k]), ev1[k])
                              for k in bad], prefix=prompts.PREFIX)
        for k, o in zip(bad, fixed):
            o = prompts.assemble(checks.strip_think(o), items[k]["meds"])
            e = checks.evaluate(o, items[k]["source"], items[k]["meds"], cfg.min_bangla_ratio)
            # keep the repaired text only if it is not worse
            if len(e["unsupported_numbers"]) <= len(ev1[k]["unsupported_numbers"]) and \
                    len(e["missing_headings"]) <= len(ev1[k]["missing_headings"]):
                final[k], evf[k], rep[k] = o, e, True
        log.info("repaired %d notes | passed after repair: %d/%d", len(bad), sum(e["passed"] for e in evf), len(evf))
    return [dict(note_id=row.note_id, hadm_id=str(row.hadm_id), source=it["source"], meds=it["meds"],
                 course_chars=it["course_chars"], output_v1=d, eval_v1=e1, output_final=fo, eval_final=ef,
                 repaired=r)
            for (_, row), it, d, e1, fo, ef, r in zip(chunk.iterrows(), items, drafts, ev1, final, evf, rep)]


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _summarize(ev: list[dict], course_chars: int) -> dict:
    def agg(key):
        e = [r[key] for r in ev]
        rec = [x["med_recall"] for x in e if x["med_recall"] is not None]
        return dict(n=len(e), pass_rate=float(np.mean([x["passed"] for x in e])),
                    med_recall_mean=float(np.mean(rec)) if rec else None,
                    all_meds_present=float(np.mean([r == 1 for r in rec])) if rec else None,
                    any_unsupported_term=float(np.mean([bool(x["unsupported_terms"]) for x in e])),
                    any_unsupported_number=float(np.mean([bool(x["unsupported_numbers"]) for x in e])),
                    missing_headings=float(np.mean([bool(x["missing_headings"]) for x in e])),
                    placeholder_leak=float(np.mean([x["placeholder_leak"] for x in e])),
                    bangla_ratio_mean=float(np.mean([x["bangla_ratio"] for x in e])),
                    out_chars_median=float(np.median([x["out_chars"] for x in e])))
    return {"first_pass": agg("eval_v1"), "final": agg("eval_final"),
            "repaired_share": float(np.mean([r["repaired"] for r in ev])),
            "meds_per_note_mean": float(np.mean([r["eval_final"]["n_meds"] for r in ev])),
            "truncated_course_share": float(np.mean([r["course_chars"] < course_chars for r in ev]))}


def _plots(summary, ev, fdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["pass_rate", "all_meds_present", "any_unsupported_term", "any_unsupported_number", "missing_headings"]
    v1 = [summary["first_pass"][k] or 0 for k in keys]
    v2 = [summary["final"][k] or 0 for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - 0.2, v1, 0.4, label="first pass"); ax.bar(x + 0.2, v2, 0.4, label="after repair")
    ax.set_xticks(x, keys, rotation=20); ax.set_ylim(0, 1); ax.legend(); ax.set_title("Automatic checks")
    fig.tight_layout(); fig.savefig(fdir / "checks_before_after.png", dpi=150); plt.close(fig)
    rec = [r["eval_final"]["med_recall"] for r in ev if r["eval_final"]["med_recall"] is not None]
    if rec:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.hist(rec, bins=np.linspace(0, 1, 11), color="#55A868"); ax.set_xlabel("medication recall (final)")
        fig.tight_layout(); fig.savefig(fdir / "med_recall_hist.png", dpi=150); plt.close(fig)


def _progress(keys, parts, done_before) -> pd.DataFrame:
    """One row per finished chunk: notes, first-pass / final pass rate, repairs (aggregates only)."""
    rows = []
    for k, part in zip(keys, parts):
        if not part:
            continue
        rows.append({"chunk": "/".join(Path(k).parts[-2:]).replace("metrics_", "chunk_").replace(".jsonl", ""),
                     "notes": len(part), "first_pass": float(np.mean([r["eval_v1"]["passed"] for r in part])),
                     "final_pass": float(np.mean([r["eval_final"]["passed"] for r in part])),
                     "repaired": int(sum(r["repaired"] for r in part)),
                     "source": "checkpoint" if k in done_before else "this session"})
    return pd.DataFrame(rows)


def _ckpt_overview(store, run_key, cfg) -> pd.DataFrame:
    """Every run folder in the bucket with its finished chunks, so a changed run_name / prompt version is obvious."""
    rows = {}
    for k in store.list("ckpt"):
        parts = k.split("/")
        if len(parts) >= 3:
            r = rows.setdefault(parts[1], {"chunks_finished": 0, "first_pass_saved": 0})
            name = parts[-1]
            r["chunks_finished"] += name.startswith("chunk_")
            r["first_pass_saved"] += name.startswith("draft_")
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("run folder in bucket").reset_index() \
        if rows else pd.DataFrame({"run folder in bucket": [], "chunks_finished": []})
    cur = run_key.split("/", 1)[1]
    df["used now"] = np.where(df["run folder in bucket"] == cur, "◀ this run", "")
    log.info("checkpoints in the bucket (chunk size %d): %s", cfg.chunk_size,
             ", ".join(f"{r['run folder in bucket']}={r['chunks_finished']}" for _, r in df.iterrows()) or "none")
    others = df[(df["run folder in bucket"] != cur) & (df.chunks_finished > 0)]
    if len(others):
        log.warning("This run uses '%s'. Chunks in other folders (%s) belong to another run_name / prompt version "
                    "and are not mixed in.", cur, ", ".join(others["run folder in bucket"]))
    return df


def run(cfg: Config, gen=None) -> dict:
    t0 = time.time()
    out, priv = _setup(cfg)
    store = LocalStore(cfg.local_store or priv / "demo_store", cfg.gcs_prefix) if cfg.demo else make_store(cfg)
    # %% Prepare note shards | One BigQuery scan → shards in the bucket (cached for later sessions).
    shards = _demo_shards(cfg, store) if cfg.demo else notes.prepare_shards(cfg, store)
    run_key = f"ckpt/{cfg.run_name}-{prompts.VERSION}"          # new prompt version -> fresh checkpoints
    deadline = t0 + cfg.max_runtime_hours * 3600
    chunks_this_session, stopped_early = 0, False
    done_before = {k for sh in shards for k in store.list(f"{run_key}/{sh}") if Path(k).name.startswith("metrics_")}
    if done_before:
        log.info("loaded from checkpoint: %d chunks already finished in earlier sessions", len(done_before))
    ckpt_overview = _ckpt_overview(store, run_key, cfg)
    # show: ckpt_overview

    # %% Generate Bangla instructions (resumable) | Each finished chunk is committed to the bucket. Stop any time; Run All continues.
    for shard in shards:
        skey = f"{run_key}/{shard}"
        if store.exists(f"{skey}/_DONE"):
            continue
        df = notes.load_shard(cfg, store, shard)
        n_chunks = int(np.ceil(len(df) / cfg.chunk_size))
        done = {int(Path(k).stem.split("_")[1]) for k in store.list(skey) if Path(k).name.startswith("chunk_")}
        log.info("%s: %d notes, %d/%d chunks already done", shard, len(df), len(done), n_chunks)
        for ci in range(n_chunks):
            if ci in done:
                continue
            if time.time() > deadline or (cfg.debug_stop_after_chunks is not None and chunks_this_session >= cfg.debug_stop_after_chunks):
                stopped_early = True
                break
            if gen is None:
                from .llm import Generator
                gen = Generator(cfg)
            dloc, dkey = priv / "ckpt" / shard / f"draft_{ci:05d}.jsonl", f"{skey}/draft_{ci:05d}.jsonl"
            raw = _read_jsonl(dloc)[0]["raw"] if store.get(dkey, dloc) else None
            if raw:
                log.info("%s chunk %d: first pass loaded from checkpoint -> only the repair pass runs", shard, ci + 1)

            def save_raw(r, dloc=dloc, dkey=dkey):
                _write_jsonl(dloc, [{"raw": r}])
                store.put(dloc, dkey)
            recs = _process_chunk(gen, df.iloc[ci * cfg.chunk_size:(ci + 1) * cfg.chunk_size], cfg, raw, save_raw)
            loc = priv / "ckpt" / shard / f"chunk_{ci:05d}.jsonl"
            _write_jsonl(loc, recs)
            _write_jsonl(loc.with_name(f"metrics_{ci:05d}.jsonl"),
                         [{k: r[k] for k in ("note_id", "course_chars", "eval_v1", "eval_final", "repaired")} for r in recs])
            store.put(loc.with_name(f"metrics_{ci:05d}.jsonl"), f"{skey}/metrics_{ci:05d}.jsonl")
            store.put(loc, f"{skey}/chunk_{ci:05d}.jsonl")         # chunk file last = commit marker
            chunks_this_session += 1
            log.info("%s chunk %d/%d | first-pass pass=%.2f | repaired %d | %.1f min",
                     shard, ci + 1, n_chunks, np.mean([r["eval_v1"]["passed"] for r in recs]),
                     sum(r["repaired"] for r in recs), (time.time() - t0) / 60)
        if stopped_early:
            break
        (priv / "_DONE").write_text("1")
        store.put(priv / "_DONE", f"{skey}/_DONE")

    # %% Aggregate the automatic checks | Over every finished chunk from all sessions. The first table lists each chunk saved in the bucket (`checkpoint` = finished in an earlier session).
    # show: progress
    # show: pd.DataFrame({k: summary[k] for k in ("first_pass", "final") if k in summary})
    from concurrent.futures import ThreadPoolExecutor
    metric_keys, chunk_keys = [], []
    for shard in shards:
        keys = set(store.list(f"{run_key}/{shard}"))
        for k in sorted(keys):
            if Path(k).name.startswith("chunk_"):
                chunk_keys.append(k)
                mk = str(Path(k).with_name(Path(k).name.replace("chunk_", "metrics_"))).replace("\\", "/")
                if mk in keys:
                    metric_keys.append(mk)

    def _fetch(k):
        loc = priv / "agg" / k
        store.get(k, loc)
        return _read_jsonl(loc)

    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(_fetch, metric_keys))
    ev = [r for part in parts for r in part]
    progress = _progress(metric_keys, parts, done_before)
    n_total = sum(len(notes.load_shard(cfg, store, s)) for s in shards) if cfg.demo else None
    if not ev:
        log.warning("No finished chunks yet.")
        return {"done_notes": 0}
    summary = dict(config=cfg.to_dict(), backend=getattr(gen, "backend", None), done_notes=len(ev),
                   complete=not stopped_early, **_summarize(ev, cfg.course_chars),
                   session_runtime_min=round((time.time() - t0) / 60, 2), store=store.uri(run_key))
    if n_total:
        summary["total_notes"] = n_total
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    _plots(summary, ev, out / "figures")

    # %% Human-evaluation sheet + report | The sheet stays private; the report holds aggregates only.
    rows = []
    for k in chunk_keys[:4]:
        rows += _fetch(k)
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(rows), min(cfg.human_eval_n, len(rows)), replace=False)
    sheet = priv / "human_eval_sheet.csv"
    pd.DataFrame([{"note_id": rows[i]["note_id"], "source_sections": rows[i]["source"],
                   "bangla_output": rows[i]["output_final"], "auto_passed": rows[i]["eval_final"]["passed"],
                   "accuracy_1to5": "", "completeness_1to5": "", "readability_1to5": "",
                   "harmful_error_yes_no": "", "comments": ""} for i in pick]).to_csv(sheet, index=False, encoding="utf-8-sig")
    store.put(sheet, f"runs/{cfg.run_name}/private/human_eval_sheet.csv")
    if cfg.demo:   # synthetic -> safe to keep for the README
        _write_jsonl(out / "demo_results.jsonl", rows)
    from .report import build as build_report
    build_report(out, rows if cfg.demo else None)        # real outputs never go into the report
    log.info("Report -> %s", out / "report" / "REPORT.md")
    store.put_dir(out, f"runs/{cfg.run_name}/results")
    if cfg.cleanup_private and not cfg.demo:
        shutil.rmtree(priv, ignore_errors=True)

    status = "COMPLETE" if not stopped_early else "PAUSED (re-run the notebook to continue)"
    log.info("%s | %d notes done | final pass=%.2f | med recall=%s | session %.1f min", status, len(ev),
             summary["final"]["pass_rate"], summary["final"]["med_recall_mean"], summary["session_runtime_min"])
    return summary
