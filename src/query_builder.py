"""
Turn a new anomaly (structured fields + a free-text engineer note) into a
retrieval query string. This is the "structured-to-text" bridge described
in the project design: the input to the system is not a typed chatbot
question, it's an anomaly report, same shape as the historical incidents
it's being matched against.
"""
from taxonomy import EQUIPMENT_CLASSES, COMPONENTS


def build_query(equipment_class: str, component: str, engineer_note: str, symptom_keywords: list[str] | None = None) -> str:
    assert equipment_class in EQUIPMENT_CLASSES, f"unknown equipment_class: {equipment_class}"
    assert component in COMPONENTS[equipment_class], f"unknown component for {equipment_class}: {component}"

    parts = [f"Equipment: {equipment_class} | Component: {component}"]
    if symptom_keywords:
        parts.append(f"Observed symptoms: {', '.join(symptom_keywords)}")
    parts.append(f"Engineer note: {engineer_note}")
    return "\n".join(parts)
