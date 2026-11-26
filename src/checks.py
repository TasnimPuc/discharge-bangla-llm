"""Automatic hallucination / faithfulness checks for Bangla outputs."""
from __future__ import annotations

import re

from .prompts import HEADINGS

BN2EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
ALLOWED_LATIN = {"mg", "mcg", "ml", "po", "iv", "im", "bid", "tid", "qid", "qhs", "qam", "qpm", "prn", "daily",
                 "ecg", "ekg", "ct", "mri", "icu", "bp", "kg", "unit", "units", "tab", "tablet", "tablets",
                 "capsule", "capsules", "inhaler", "puff", "puffs", "xl", "er", "sr", "dr", "hcl", "and", "or"}
UNIT_RE = r"(?:mg|mcg|g|ml|units?|meq|মিলিগ্রাম|মি\.?\s?গ্রা\.?|মাইক্রোগ্রাম|ইউনিট|মিলি)"


def latin_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-']{2,}", text)]


def numbers(text: str) -> set[str]:
    t = text.translate(BN2EN)
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", t)}


def checked_numbers(output: str) -> set[str]:
    """Numbers that carry clinical meaning: with a unit, decimals, or >= 2 digits (not list markers)."""
    t = re.sub(r"(?m)^\s*\d+[\.\)]\s", " ", output.translate(BN2EN))
    found = set(re.findall(r"(\d+(?:\.\d+)?)\s*" + UNIT_RE, t, flags=re.I))
    found |= {n for n in re.findall(r"\d+\.\d+|\d{2,}", t)}
    return {n.lstrip("0") or "0" for n in found} - {"12", "24"}       # hour intervals from glossary


def med_found(key: str, out_lower: str) -> bool:
    return all(re.search(r"\b" + re.escape(w) + r"\b", out_lower) for w in key.split())


def bangla_ratio(text: str) -> float:
    bn = len(re.findall(r"[ঀ-৿]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return bn / max(bn + la, 1)


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("</think>")[-1].strip()


def evaluate(output: str, source: str, meds: list[dict], min_bangla_ratio: float = 0.55) -> dict:
    out_l = output.lower()
    missing = [m["name"] for m in meds if not med_found(m["key"], out_l)]
    src_words = set(latin_words(source))
    unsupported = sorted({w for w in latin_words(output) if w not in src_words and w not in ALLOWED_LATIN})
    bad_nums = sorted(checked_numbers(output) - numbers(source), key=float)
    missing_head = [h for h in HEADINGS if h.replace("###", "").strip() not in output]
    br = bangla_ratio(output)
    leak = ("[redacted]" in out_l) or ("___" in output)
    r = dict(n_meds=len(meds), n_meds_found=len(meds) - len(missing),
             med_recall=(len(meds) - len(missing)) / len(meds) if meds else None,
             missing_meds=missing, unsupported_terms=unsupported, unsupported_numbers=bad_nums,
             missing_headings=missing_head, bangla_ratio=round(br, 3), low_bangla=br < min_bangla_ratio,
             placeholder_leak=leak, out_chars=len(output), empty=len(output.strip()) == 0)
    r["passed"] = not (missing or unsupported or bad_nums or missing_head or r["low_bangla"] or leak or r["empty"])
    return r
