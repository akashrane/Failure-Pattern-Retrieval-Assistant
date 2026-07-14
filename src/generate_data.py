"""
Generate a synthetic corpus of fleet failure/incident reports.

IMPORTANT: this data is LLM-generated and synthetic. It is structurally
grounded in a realistic FMEA-style failure taxonomy (see taxonomy.py) so
the *patterns* are representative of real rotating-equipment failure
modes, but no report describes a real unit, a real customer, or a real
incident. Say so explicitly in your README and in any interview — this
is what makes the project defensible rather than a claim to have real
fleet data.

Usage:
    python src/generate_data.py --n 400 --out data/incidents.json
"""
import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from taxonomy import (
    COMPONENTS,
    EQUIPMENT_CLASSES,
    FAILURE_MODES,
    SEVERITY_LEVELS,
    SYMPTOM_KEYWORDS,
)

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are generating SYNTHETIC training data: realistic but fictional \
industrial-equipment failure/incident reports for a reliability-engineering RAG \
portfolio project. Each report should read like a real field engineer's write-up: \
concrete, technical, and specific, but must not reference any real company, real \
turbine model, or real incident. Output strict JSON only, matching the schema given."""

REPORT_SCHEMA_HINT = """Return a single JSON object with these exact fields:
{
  "equipment_class": string (one of the given options),
  "component": string (one of the given options for that equipment class),
  "failure_mode": string (one of the given options),
  "severity": string (one of the given options),
  "symptom_narrative": string (2-4 sentences, first-person field-engineer style,
       describing what was observed -- reference at least one of the given
       symptom keywords naturally in the text),
  "root_cause_narrative": string (2-4 sentences explaining the diagnosed root cause),
  "resolution_narrative": string (1-3 sentences describing the corrective action taken),
  "downtime_hours": number (realistic for the severity level),
  "unit_age_years": number (0-30)
}"""


def build_user_prompt(equipment_class: str, component: str, failure_mode: str, severity: str) -> str:
    symptoms = ", ".join(random.sample(SYMPTOM_KEYWORDS, k=3))
    return (
        f"Generate one incident report.\n"
        f"equipment_class: {equipment_class}\n"
        f"component: {component}\n"
        f"failure_mode: {failure_mode}\n"
        f"severity: {severity}\n"
        f"Pick from / reference these symptom keywords where natural: {symptoms}\n\n"
        f"{REPORT_SCHEMA_HINT}"
    )


def generate_one(equipment_class: str, component: str, failure_mode: str, severity: str) -> dict:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        temperature=0.9,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(equipment_class, component, failure_mode, severity)},
        ],
    )
    report = json.loads(resp.choices[0].message.content)
    report["id"] = str(uuid.uuid4())
    report["synthetic"] = True
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--out", type=str, default="data/incidents.json")
    args = parser.parse_args()

    reports = []
    for _ in tqdm(range(args.n), desc="Generating synthetic incidents"):
        equipment_class = random.choice(EQUIPMENT_CLASSES)
        component = random.choice(COMPONENTS[equipment_class])
        failure_mode = random.choice(FAILURE_MODES)
        severity = random.choice(SEVERITY_LEVELS)
        try:
            report = generate_one(equipment_class, component, failure_mode, severity)
            reports.append(report)
        except Exception as e:  # keep going, log and skip on transient API errors
            print(f"skipped one report due to error: {e}")
            time.sleep(2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2))
    print(f"Wrote {len(reports)} synthetic incident reports to {out_path}")


if __name__ == "__main__":
    main()
