"""Prompts: grounded medication checklist + fixed Bangla output template + repair prompt."""
from __future__ import annotations

HEADINGS = ["### আপনার কী হয়েছিল", "### আপনার ঔষধ", "### ফলো-আপ (কবে ডাক্তার দেখাবেন)",
            "### কখন দ্রুত হাসপাতালে যাবেন", "### অন্যান্য পরামর্শ"]

SYSTEM = f"""You turn hospital discharge summaries into simple, patient-friendly instructions in Bengali (Bangla) for the patient and family.

STRICT RULES
1. Write in plain, everyday Bangla (about class-6 reading level), short sentences, no medical jargon. If a medical word is unavoidable, explain it in simple Bangla.
2. Medicine names: copy them EXACTLY in English letters as written in the MEDICATION CHECKLIST (for example "Metoprolol Succinate XL"). Never translate or transliterate a medicine name into Bangla script.
3. Include EVERY medicine from the checklist, each on its own bullet, with the dose and timing exactly as in the summary. Write doses in English digits as written (e.g. "81 mg").
4. Use ONLY information in the summary. Do not add medicines, doses, tests, dates, diagnoses, warning signs or advice that are not in the summary.
5. If something important is missing or unclear, write: "এই বিষয়ে আপনার ডাক্তারকে জিজ্ঞেস করুন।"
6. "[REDACTED]" means hidden information: skip it, never write names, dates, phone numbers or places.
7. Output only the answer, using exactly these five headings in this order:
{chr(10).join(HEADINGS)}

Medicine bullet format:
- **<Medicine name in English>** — কতটুকু: <dose> — কখন: <timing in Bangla> — কেন: <reason, only if the summary says it>

Timing glossary: PO = মুখে খাবেন; DAILY/QD = দিনে ১ বার; BID = দিনে ২ বার; TID = দিনে ৩ বার; QID = দিনে ৪ বার; QHS = রাতে ঘুমানোর আগে; QAM = সকালে; QPM = সন্ধ্যায়; PRN = প্রয়োজন হলে; Q6H/Q8H = প্রতি ৬/৮ ঘণ্টা পর পর; with meals = খাবারের সাথে."""


def user_message(source: str, meds: list[dict]) -> str:
    if meds:
        checklist = "\n".join(f"{i}. {m['name']}" for i, m in enumerate(meds, 1))
    else:
        checklist = "(No discharge medicine list was found. Under 'আপনার ঔষধ' write only what the summary says, or rule 5.)"
    return (f"DISCHARGE SUMMARY (selected sections):\n<<<\n{source}\n>>>\n\n"
            f"MEDICATION CHECKLIST (all must appear, names exactly in English):\n{checklist}\n\n"
            "Write the Bangla patient instructions now.")


def messages(source: str, meds: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(source, meds)}]


def repair_messages(source: str, meds: list[dict], draft: str, problems: dict) -> list[dict]:
    fixes = []
    if problems.get("missing_meds"):
        fixes.append("These checklist medicines are missing or not written in English letters: "
                     + ", ".join(problems["missing_meds"]) + ".")
    if problems.get("unsupported_terms"):
        fixes.append("These English terms are NOT in the summary, remove them unless they are in the summary: "
                     + ", ".join(problems["unsupported_terms"][:15]) + ".")
    if problems.get("unsupported_numbers"):
        fixes.append("These numbers are NOT in the summary, remove or correct them: "
                     + ", ".join(problems["unsupported_numbers"][:15]) + ".")
    if problems.get("missing_headings"):
        fixes.append("Use all five required headings exactly.")
    if problems.get("low_bangla"):
        fixes.append("Write the explanation in Bangla (only medicine names in English).")
    if problems.get("placeholder_leak"):
        fixes.append("Do not write [REDACTED] or ___.")
    return messages(source, meds) + [
        {"role": "assistant", "content": draft},
        {"role": "user", "content": "Your answer has problems:\n- " + "\n- ".join(fixes) +
         "\nRewrite the COMPLETE answer, following every rule."}]


# ---------------------------------------------------------------------------------------------------------------
# v2: the medicine section is written by code (exact names, doses and timing from the summary), the LLM writes only
# the four explanation sections. Safer (no invented medicines), and ~2x fewer output tokens -> faster, no truncation.
# ---------------------------------------------------------------------------------------------------------------
import re as _re

VERSION = "v2"
MED_HEADING = HEADINGS[1]
LLM_HEADINGS = [h for h in HEADINGS if h != MED_HEADING]
PREFIX = LLM_HEADINGS[0] + "\n"                                      # answer starts with the first heading

SYSTEM_V2 = f"""You turn hospital discharge summaries into simple, patient-friendly instructions in Bengali (Bangla) for the patient and family.

STRICT RULES
1. Plain, everyday Bangla (class-6 reading level), short sentences, no medical jargon; explain any unavoidable medical word.
2. Use ONLY information in the summary. Do not add tests, dates, diagnoses, warning signs, doses or advice that are not in it.
3. Do NOT list medicines: the medicine list is added separately. You may say "ঔষধ নিয়মিত খাবেন" in general.
4. If something important is missing or unclear, write: "এই বিষয়ে আপনার ডাক্তারকে জিজ্ঞেস করুন।"
5. "[REDACTED]" or "___" means hidden information: skip it, never write names, dates, phone numbers or places.
6. Be brief: 2-5 short bullet points per heading, about 200 words in total.
7. Output exactly these four headings in this order, nothing before or after:
{chr(10).join(LLM_HEADINGS)}"""


def messages_v2(source: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_V2},
            {"role": "user", "content": f"DISCHARGE SUMMARY (selected sections):\n<<<\n{source}\n>>>\n\n"
                                        "Write the four Bangla sections now."}]


def repair_messages_v2(source: str, draft: str, problems: dict) -> list[dict]:
    fixes = []
    if problems.get("unsupported_numbers"):
        fixes.append("These numbers are NOT in the summary, remove or correct them: "
                     + ", ".join(problems["unsupported_numbers"][:15]) + ".")
    if problems.get("unsupported_terms"):
        fixes.append("These English words are NOT in the summary, remove them: "
                     + ", ".join(problems["unsupported_terms"][:15]) + ".")
    if problems.get("missing_headings"):
        fixes.append("Use all four headings exactly: " + " | ".join(LLM_HEADINGS) + ".")
    if problems.get("low_bangla"):
        fixes.append("Write in Bangla.")
    return messages_v2(source) + [
        {"role": "assistant", "content": draft},
        {"role": "user", "content": "Your answer has problems:\n- " + "\n- ".join(fixes) +
         "\nRewrite the COMPLETE answer (four headings), following every rule."}]


_SIG = [(r"\bPO\b|by mouth", "মুখে খাবেন"), (r"\b(?:DAILY|QD|QDAY)\b|once a day", "দিনে ১ বার"),
        (r"\bBID\b|twice a day", "দিনে ২ বার"), (r"\bTID\b|three times a day", "দিনে ৩ বার"),
        (r"\bQID\b|four times a day", "দিনে ৪ বার"), (r"\bQHS\b|at bedtime", "রাতে ঘুমানোর আগে"),
        (r"\bQAM\b|in the morning", "সকালে"), (r"\bQPM\b|in the evening", "সন্ধ্যায়"),
        (r"\bPRN\b|as needed", "প্রয়োজন হলে"), (r"with meals|with food", "খাবারের সাথে"),
        (r"\b(?:SL|sublingual)\b", "জিভের নিচে"), (r"\b(?:INH|inhaled?)\b", "শ্বাসের সাথে টেনে নেবেন"),
        (r"\b(?:SC|SQ|subcutaneous)\b", "চামড়ার নিচে ইনজেকশন"), (r"\bTOP\b|topical", "চামড়ায় লাগাবেন")]
_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def sig_bangla(sig: str) -> str:
    out = [bn for pat, bn in _SIG if _re.search(pat, sig, flags=_re.I)]
    for h in _re.findall(r"\bQ(\d{1,2})H\b", sig, flags=_re.I):
        out.append(f"প্রতি {h.translate(_BN)} ঘণ্টা পর পর")
    return ", ".join(dict.fromkeys(out))


def med_section(meds: list[dict]) -> str:
    """Medicine list built from the summary itself: exact English name + original dose/timing + Bangla timing."""
    lines = [MED_HEADING]
    if not meds:
        lines.append("- ছাড়পত্রে ঔষধের তালিকা পাওয়া যায়নি। এই বিষয়ে আপনার ডাক্তারকে জিজ্ঞেস করুন।")
    for m in meds:
        line = _re.sub(r"\[\s*REDACTED\s*\]|_{2,}", " ", m.get("line", ""), flags=_re.I)
        sig = _re.sub(r"^\s*" + _re.escape(m["name"]), "", line, flags=_re.I).strip(" -,:;")
        bn = sig_bangla(sig)
        lines.append(f"- **{m['name']}**" + (f" — {sig}" if sig else "") + (f" — {bn}" if bn else ""))
    lines.append("- কোনো ঔষধ বন্ধ বা পরিবর্তনের আগে আপনার ডাক্তারকে জিজ্ঞেস করুন।")
    return "\n".join(lines)


def clean(text: str) -> str:
    """Remove leaked placeholders and empty bullets."""
    text = _re.sub(r"\[\s*REDACTED\s*\]|_{2,}", "", text, flags=_re.I)
    return "\n".join(l for l in text.splitlines() if l.strip() not in ("-", "*", "•")).strip()


def assemble(llm_text: str, meds: list[dict]) -> str:
    """LLM sections in the fixed order + the code-written medicine section as section 2.
    Any medicine section the model wrote anyway is dropped; missing headings stay missing (checks flag them)."""
    keys = {h.replace("###", "").strip(): h for h in HEADINGS}
    sections, cur = {}, None
    for line in clean(llm_text).splitlines():
        m = _re.match(r"^\s*#{1,4}\s*(.+?)\s*$", line)
        hit = next((h for k, h in keys.items() if m and k in m.group(1)), None) if m else None
        if hit:
            cur = hit
            sections.setdefault(cur, [])
            continue
        if cur is None:                                              # text before any heading -> first section
            cur = LLM_HEADINGS[0]
            sections.setdefault(cur, [])
        sections[cur].append(line)
    parts = []
    for h in HEADINGS:
        if h == MED_HEADING:
            parts.append(med_section(meds))
        elif h in sections and "\n".join(sections[h]).strip():
            parts.append(h + "\n" + "\n".join(sections[h]).strip())
    return "\n".join(parts)


def llm_part(text: str) -> str:
    """The model-written part of an assembled answer (for the repair prompt)."""
    return _re.sub(_re.escape(MED_HEADING) + r".*?(?=\n###|\Z)", "", text, flags=_re.S).strip()
