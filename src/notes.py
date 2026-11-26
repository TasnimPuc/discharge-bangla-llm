"""Fetch MIMIC-IV-Note discharge summaries and turn them into compact, grounded model inputs."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

from . import gcp

log = logging.getLogger(__name__)

NOTES_SQL = """
SELECT note_id, subject_id, hadm_id, text, MOD(ABS(FARM_FINGERPRINT(note_id)), {num_shards}) AS shard
FROM `{NOTE}.discharge`
WHERE LENGTH(text) BETWEEN {min_chars} AND {max_chars}
  AND REGEXP_CONTAINS(text, r'(?i)discharge medications\\s*:')
{order}
{limit}
"""

HEADINGS = [
    "allergies", "chief complaint", "major surgical or invasive procedure", "history of present illness",
    "past medical history", "social history", "family history", "physical exam", "pertinent results",
    "brief hospital course", "transitional issues", "medications on admission", "discharge medications",
    "discharge disposition", "discharge diagnosis", "discharge condition", "discharge instructions",
    "followup instructions", "facility",
]
_HEAD_RE = re.compile(r"^[ \t]*(" + "|".join(re.escape(h) for h in HEADINGS) + r")[ \t]*:", re.I | re.M)

ROUTES = {"po", "iv", "im", "sc", "sq", "subq", "sl", "pr", "inh", "ih", "neb", "top", "tp", "td", "ng",
          "pv", "ou", "od", "os", "ophth", "nu", "ppn", "tpn", "dr", "pb"}
UNITS = {"mg", "mcg", "g", "gm", "ml", "unit", "units", "tab", "tabs", "tablet", "tablets", "cap", "caps",
         "capsule", "capsules", "puff", "puffs", "drop", "drops", "patch", "meq", "l", "spray", "sprays", "%"}
STOP = {"rx", "disp", "sig", "refills", "take", "x", "*nf*"}
FORM_WORDS = {"extended", "release", "delayed", "xl", "er", "sr", "cr", "dr", "ec", "odt", "hcl",
              "succinate", "tartrate", "sodium", "potassium", "calcium", "magnesium", "oral", "tablet",
              "capsule", "solution", "suspension", "liquid", "inhaler", "nasal", "ophthalmic", "topical",
              "cream", "ointment", "gel", "patch", "injection", "chewable", "dose"}
TWO_WORD = {"insulin", "ferrous", "polyethylene", "sodium", "potassium", "calcium", "magnesium", "fish"}


def prepare_shards(cfg, store) -> list[str]:
    """One BigQuery scan for the whole corpus, split into shard parquet files in the checkpoint store.
    Returns shard names. Re-runs only read the manifest (no BigQuery cost)."""
    tag = "full" if cfg.n_notes is None else f"sample{cfg.n_notes}"
    man_key = f"notes/{tag}/manifest.json"
    man_local = Path(cfg.private_dir) / man_key
    if store.get(man_key, man_local):
        return json.loads(man_local.read_text())["shards"]
    client = gcp.bq_client(cfg.project_id)
    note = gcp.resolve_dataset(client, cfg.note_dataset, cfg.note_candidates, "discharge")
    if cfg.n_notes is None:
        order, limit, nsh = "", "", cfg.num_shards          # sorted in pandas (no huge ORDER BY)
    else:
        order, limit, nsh = f"ORDER BY FARM_FINGERPRINT(CONCAT(note_id, '{cfg.seed}'))", f"LIMIT {int(cfg.n_notes)}", 1
    df = gcp.query_df(client, NOTES_SQL.format(NOTE=note, min_chars=cfg.min_chars, max_chars=cfg.max_chars,
                                               num_shards=nsh, order=order, limit=limit))
    if cfg.n_notes is not None:
        df["shard"] = 0
    else:
        df = df.sort_values(["shard", "note_id"], kind="stable")
    log.info("Fetched %d discharge summaries -> %d shards", len(df), df.shard.nunique())
    names = []
    for sh, d in df.groupby("shard", sort=True):
        name = f"{tag}/shard_{int(sh):03d}"
        loc = Path(cfg.private_dir) / "notes" / f"{name}.parquet"
        loc.parent.mkdir(parents=True, exist_ok=True)
        d.drop(columns="shard").reset_index(drop=True).to_parquet(loc, index=False)
        store.put(loc, f"notes/{name}.parquet")
        names.append(name)
    man_local.parent.mkdir(parents=True, exist_ok=True)
    man_local.write_text(json.dumps({"shards": names, "n_notes": int(len(df))}))
    store.put(man_local, man_key)
    return names


def load_shard(cfg, store, name) -> pd.DataFrame:
    loc = Path(cfg.private_dir) / "notes" / f"{name}.parquet"
    if not loc.exists() and not store.get(f"notes/{name}.parquet", loc):
        raise FileNotFoundError(f"shard {name} missing in store")
    return pd.read_parquet(loc)


def split_sections(text: str) -> dict[str, str]:
    hits = list(_HEAD_RE.finditer(text))
    out: dict[str, str] = {}
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        key = m.group(1).lower()
        body = text[m.end():end].strip()
        if body and key not in out:
            out[key] = body
    return out


def _clean(s: str) -> str:
    s = s.replace("___", "[REDACTED]")
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def med_key(name: str) -> str:
    """Matching key: generic first word, or two words for salts/insulins (e.g. 'potassium chloride')."""
    words = re.findall(r"[a-z][a-z\-']+", name.lower())
    if not words:
        return ""
    if words[0] in TWO_WORD and len(words) > 1 and words[1] not in FORM_WORDS - TWO_WORD:
        return " ".join(words[:2])
    core = [w for w in words if w not in FORM_WORDS or w in TWO_WORD]
    return core[0] if core else words[0]


def extract_meds(section: str) -> list[dict]:
    """Parse the numbered 'Discharge Medications' list -> [{'name', 'key', 'line'}]."""
    if not section:
        return []
    s = re.sub(r"[ \t](\d{1,2})[\.\)][ \t]+(?=[A-Za-z])", r"\n\1. ", section)   # one-line lists
    meds, seen = [], set()
    for line in s.splitlines():
        m = re.match(r"^\s*\d{1,2}[\.\)]\s+(.+)", line)
        if not m:
            continue
        body = re.sub(r"\(.*?\)|\[.*?\]", " ", m.group(1))
        name = []
        for tok in body.split():
            t = tok.lower().strip(",.;:*")
            if not t:
                continue
            if re.search(r"\d", t) or t in ROUTES or t in UNITS or t in STOP:
                break
            name.append(tok.strip(",.;:*"))
        full = " ".join(name).strip()
        key = med_key(full)
        if len(key) >= 3 and key not in seen and "redacted" not in key:
            seen.add(key)
            meds.append({"name": full, "key": key, "line": _clean(m.group(1))[:160]})
    return meds


ORDER = [("discharge diagnosis", 1500), ("discharge condition", 400), ("allergies", 300),
         ("brief hospital course", None), ("discharge medications", 3500),
         ("discharge instructions", 3500), ("followup instructions", 1200), ("discharge disposition", 200)]


def build_input(text: str, cfg) -> dict:
    sec = split_sections(text)
    parts = []
    for key, cap in ORDER:
        body = sec.get(key)
        if not body:
            continue
        cap = cfg.course_chars if cap is None else cap
        body = _clean(body)
        if len(body) > cap:
            body = body[:cap].rsplit(" ", 1)[0] + " ..."
        parts.append(f"## {key.title()}\n{body}")
    src = "\n\n".join(parts)[: cfg.input_chars]
    meds = extract_meds(sec.get("discharge medications", ""))
    return {"source": src, "meds": meds, "sections_found": sorted(sec)}
