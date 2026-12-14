"""Правила научного promotion, независимые от торгового допуска."""


def predictive(row):
    skill = row.get("skill")
    ci = row.get("skill_ci")
    return bool(ci and skill is not None and skill >= 0.002 and ci[0] >= -0.0025)


def evidence(row):
    ci = row.get("skill_ci")
    return {
        "predictive_candidate": predictive(row),
        "skill": row.get("skill"),
        "nominal_ci": ci,
        "fit_seconds": row.get("timings", {}).get("fit"),
        "shadow_rows": (row.get("shadow") or {}).get("rows", 0),
        "version": "deterministic-judge/1",
    }
