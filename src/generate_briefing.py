"""
Generate the "similar cases" briefing: given a new anomaly and its top
retrieved historical matches (+ the pattern-analysis result), produce a
structured, cited recommendation -- mirroring a human-in-the-loop
reliability-engineering workflow (a report the engineer reviews and
approves/edits, not an autonomous action).
"""
import os
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are a reliability-engineering assistant. You are given a NEW \
equipment anomaly and a set of HISTORICAL incident reports retrieved because they are \
similar. Your job is to write a short briefing for a human reliability engineer who will \
review and approve/edit it -- you are not making an autonomous decision.

Rules:
- Cite historical cases by their id in brackets, e.g. [case_a1b2c3], for every claim you \
  base on them.
- If the retrieved cases don't clearly support a conclusion, say so plainly instead of \
  guessing -- a false "no good match" is much better than a confident wrong answer.
- Keep it under 200 words.
- Structure: (1) likely root cause hypothesis, (2) supporting evidence from cited cases, \
  (3) suggested next action, (4) confidence (low/medium/high) and why."""


def format_case(report: dict) -> str:
    return (
        f"[case_{report['id'][:8]}] {report['equipment_class']} / {report['component']} / "
        f"{report['failure_mode']} (severity: {report['severity']})\n"
        f"  Symptoms: {report['symptom_narrative']}\n"
        f"  Root cause: {report['root_cause_narrative']}\n"
        f"  Resolution: {report['resolution_narrative']}"
    )


def generate_briefing(new_anomaly_query: str, retrieved_reports: list[dict], pattern_summary: dict) -> str:
    cases_block = "\n\n".join(format_case(r) for r in retrieved_reports)
    user_prompt = (
        f"NEW ANOMALY:\n{new_anomaly_query}\n\n"
        f"RETRIEVED HISTORICAL CASES:\n{cases_block}\n\n"
        f"PATTERN ANALYSIS (majority-vote over retrieved cases' labeled failure modes):\n"
        f"{json.dumps(pattern_summary, indent=2)}\n\n"
        f"Write the briefing now."
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content
