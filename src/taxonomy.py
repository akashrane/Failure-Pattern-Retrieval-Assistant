"""
Failure taxonomy for the synthetic incident corpus.

This is the controlled vocabulary used to (a) prompt the synthetic data
generator so reports are structurally realistic and internally consistent,
and (b) drive metadata filtering during retrieval.

Keep this file as the single source of truth — the generator, ingestion,
and retrieval modules all import from here so the taxonomy never drifts
between them.
"""

EQUIPMENT_CLASSES = [
    "gas_turbine",
    "centrifugal_compressor",
    "reciprocating_compressor",
    "generator_set",
    "gearbox",
]

COMPONENTS = {
    "gas_turbine": ["combustor", "compressor_blade", "turbine_blade", "bearing", "fuel_nozzle", "rotor_shaft"],
    "centrifugal_compressor": ["impeller", "seal", "bearing", "diaphragm", "rotor_shaft"],
    "reciprocating_compressor": ["piston", "valve", "packing", "crankshaft", "cylinder"],
    "generator_set": ["stator", "rotor", "exciter", "bearing", "cooling_system"],
    "gearbox": ["gear_teeth", "bearing", "lubrication_system", "shaft"],
}

FAILURE_MODES = [
    "bearing_wear",
    "seal_leakage",
    "blade_fouling",
    "thermal_fatigue_crack",
    "vibration_induced_looseness",
    "corrosion",
    "lubrication_breakdown",
    "unbalance",
    "misalignment",
    "foreign_object_damage",
    "fatigue_fracture",
    "overheating",
]

# Symptom keywords used both to steer generation and as a lightweight
# controlled vocabulary for query expansion during retrieval.
SYMPTOM_KEYWORDS = [
    "elevated vibration RMS",
    "rising exhaust gas temperature spread",
    "unusual audible noise",
    "oil pressure drop",
    "increased bearing temperature",
    "surge / stall event",
    "reduced output efficiency",
    "abnormal spectral peak at 1x running speed",
    "abnormal spectral peak at blade-pass frequency",
    "coolant temperature excursion",
]

SEVERITY_LEVELS = ["low", "medium", "high", "critical"]
