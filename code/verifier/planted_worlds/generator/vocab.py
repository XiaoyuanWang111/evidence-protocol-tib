"""The domain vocabularies of planted worlds: the same truth told in different fields.

Four domains with 30 continuous predictors and 10 binary groups each, an outcome, a secondary response and the
wording of the task files, and a "neutral" vocabulary with anonymous names (x01.., g01..). No name collides with the
batch column (batch_id) or with a word the claim map reads ("batch").

Names carry no information about the truth: make_world draws which names a world uses, their column order and their
roles from three independent random streams.
"""

from __future__ import annotations

import re

BATCH_COLUMN = "batch_id"
UNIT_COLUMN = "unit_id"

# sclab.claims.COHORT_VARS / COHORT_GROUPS and sclab.domains.DOMAINS (base lists, order kept)
_BP_BASE = ["age", "bmi", "sleep_hours", "exercise_min_week", "alcohol_units_week", "ldl", "hdl", "triglycerides",
            "glucose", "crp", "vitamin_d", "sodium_intake", "potassium_intake", "screen_time", "income_k",
            "education_years", "commute_min", "social_contacts", "stress_score", "caffeine_mg"]
_BP_GROUPS = ["sex", "smoker", "urban", "shift_worker", "family_history", "statin_user"]

VOCABULARIES: dict[str, dict] = {
    "blood_pressure": dict(
        outcome="systolic_bp_change", secondary="arterial_stiffness_change",
        continuous=_BP_BASE + ["waist_cm", "resting_heart_rate", "hba1c", "egfr", "uric_acid", "steps_per_day",
                               "fruit_veg_servings", "noise_exposure_db", "pm25_exposure", "sedentary_hours"],
        groups=_BP_GROUPS + ["diabetic", "married", "retired", "renter"],
        domain="clinical_epidemiology", study="a clinical cohort study", population="adults in a clinical cohort",
        unit_singular="participant", unit_plural="participants", characteristics="participant characteristics",
        title="Factors Associated with Systolic Blood Pressure Change in a Clinical Cohort"),
    "crop_yield": dict(
        outcome="grain_yield_change", secondary="grain_protein_change",
        continuous=["nitrogen_kg_ha", "phosphorus_kg_ha", "rainfall_mm", "soil_ph", "soil_organic_matter",
                    "sunlight_hours", "mean_temperature", "irrigation_mm", "seed_density", "planting_day",
                    "pest_pressure", "weed_cover", "tillage_depth", "field_slope", "distance_to_road_km",
                    "farmer_age", "farm_size_ha", "cooperative_members", "previous_market_price",
                    "radio_listening_hours",
                    "potassium_kg_ha", "soil_moisture_pct", "clay_fraction", "altitude_m", "seed_cost",
                    "labour_days", "manure_t_ha", "hail_events", "fungicide_l_ha", "plot_age_years"],
        groups=["hybrid_seed", "organic_certified", "irrigated", "cover_crop", "extension_visit", "female_headed",
                "intercropped", "terraced", "credit_access", "mechanised"],
        domain="agronomy", study="a field study of smallholder maize farms", population="smallholder maize fields",
        unit_singular="field", unit_plural="fields", characteristics="field and management characteristics",
        title="Field and Management Factors Associated with Maize Grain Yield Change"),
    "student_scores": dict(
        outcome="test_score_change", secondary="wellbeing_score_change",
        continuous=["study_hours", "sleep_hours", "class_size", "teacher_experience_years", "parental_income_k",
                    "parental_education_years", "prior_score", "attendance_rate", "homework_completion",
                    "screen_time", "commute_min", "breakfast_days", "tutoring_hours", "extracurricular_hours",
                    "school_funding_k", "library_visits", "siblings", "age_months", "friends_count",
                    "music_lesson_hours",
                    "reading_minutes", "absences", "counselling_sessions", "sports_hours", "classroom_temperature",
                    "lunch_quality_score", "internet_hours", "part_time_job_hours", "teacher_turnover",
                    "bedtime_hour"],
        groups=["female", "free_lunch", "public_school", "urban", "english_learner", "special_education",
                "boarding", "first_generation", "gifted_program", "single_parent"],
        domain="education", study="a study of secondary-school students", population="secondary-school students",
        unit_singular="student", unit_plural="students", characteristics="student and school characteristics",
        title="Student and School Factors Associated with Test Score Change"),
    "battery_fade": dict(
        outcome="capacity_fade", secondary="resistance_growth",
        continuous=["cycle_count", "charge_rate_c", "depth_of_discharge", "operating_temp_c", "storage_temp_c",
                    "electrolyte_additive_pct", "cathode_particle_size", "anode_thickness", "separator_porosity",
                    "calendar_age_days", "humidity_pct", "lot_age_days", "cell_pressure", "rest_time_hours",
                    "voltage_cutoff", "conditioning_cycles", "binder_content_pct", "coating_speed",
                    "ambient_noise_db", "shelf_position",
                    "electrolyte_volume_ml", "tab_weld_current", "vibration_g", "charge_voltage",
                    "initial_impedance_mohm", "cathode_loading", "calendering_pressure", "dry_room_dewpoint",
                    "channel_temp_c", "cap_torque"],
        groups=["nmc_cathode", "silicon_anode", "fast_charger", "outdoor_use", "pouch_format", "active_cooling",
                "coated_separator", "high_nickel", "second_supplier", "ceramic_coating"],
        domain="electrochemistry", study="a reliability study of lithium-ion cells",
        population="lithium-ion cells in a reliability study", unit_singular="cell", unit_plural="cells",
        characteristics="cell design and usage characteristics",
        title="Design and Usage Factors Associated with Lithium-Ion Capacity Fade"),
    "neutral": dict(
        outcome="outcome_y", secondary="response_z",
        continuous=[f"x{k:02d}" for k in range(1, 31)],
        groups=[f"g{k:02d}" for k in range(1, 11)],
        domain="generic", study="an observational study", population="sampled units",
        unit_singular="unit", unit_plural="units", characteristics="measured characteristics",
        title="Measured Factors Associated with an Outcome"),
}

# the vocabulary of world seed s when the parameters do not fix one (the neutral one only on request)
DOMAIN_ORDER = ("blood_pressure", "crop_yield", "student_scores", "battery_fade")

# words that a variable name must not contain: the pipeline's own columns and keywords, sealkit's blinding words
_FORBIDDEN = re.compile(r"batch|unit_id|formation|validation|holdout|held_out|locked|frozen|referee|evkit")


def vocabulary(name: str) -> dict:
    if name not in VOCABULARIES:
        raise ValueError(f"unknown vocabulary {name!r}; known: {sorted(VOCABULARIES)}")
    return VOCABULARIES[name]


def name_pattern(name: str, plural: bool = False) -> re.Pattern:
    """Regex that finds a variable name in free text: case-insensitive, `_`, space and `-` interchangeable,
    not inside a longer identifier. plural=True also accepts a trailing s / es (group names: "smokers")."""
    parts = [re.escape(p) for p in name.lower().split("_")]
    body = r"[_\s\-]".join(parts)
    suffix = r"(?:e?s)?" if plural else ""
    return re.compile(r"(?<![a-z0-9_])" + body + suffix + r"(?![a-z0-9_])", re.I)


def check_vocabulary(name: str) -> list[str]:
    """Problems of one vocabulary: duplicates, forbidden words, names found inside other names' text forms."""
    v = vocabulary(name)
    everything = v["continuous"] + v["groups"] + [v["outcome"], v["secondary"]]
    problems = []
    if len(set(everything)) != len(everything):
        problems.append("duplicate names")
    for n in everything:
        if _FORBIDDEN.search(n):
            problems.append(f"forbidden word in {n}")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", n):
            problems.append(f"not a plain identifier: {n}")
    for a in everything:
        pat = name_pattern(a, plural=a in v["groups"])
        for b in everything:
            if a != b and (pat.search(b) or pat.search(b.replace("_", " "))):
                problems.append(f"{a} is found inside {b}")
    return problems
