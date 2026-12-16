"""Local index over immutable trial evidence. Source artifacts remain in their campaign."""

import json

from . import store
from .trial_metrics import fingerprint

HISTORICAL = {
    "Night",
    "Night Adaptive",
    "Adaptive Custom",
    "Adaptive 12h",
    "Adaptive 24h",
    "Continuous Adaptive",
}


def protocol(plan):
    return fingerprint(
        [
            plan.get(k)
            for k in (
                "version",
                "snapshot",
                "short",
                "confirm_folds",
                "inner",
                "outer",
                "horizon",
                *(("horizons", "plateau_trials") if "research_mode" in plan else ()),
                *(
                    (
                        "ensemble_mode",
                        "ensemble_size",
                        "ensemble_methods",
                        "research_budget",
                        "deep_candidates",
                        "accumulator_memory",
                    )
                    if plan.get("version") == "adaptive-ensemble/1"
                    else ()
                ),
                *(
                    (
                        "calibration_windows",
                        "shadow_windows",
                        "predictive_budget",
                        "judge",
                        "shadow",
                        "accumulator",
                        "meta",
                    )
                    if plan.get("research_mode") == "intelligence"
                    else ()
                ),
                "execution",
                "environment",
                "limits",
                "epochs",
            )
        ]
    )


def sync(exclude=None):
    """Import committed trial records idempotently; partial trials remain in progress.json."""
    with store.db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS research_memory (
            campaign TEXT, task TEXT, protocol TEXT, implementation TEXT, evidence TEXT,
            PRIMARY KEY(campaign,task))""")
        jobs = db.execute("SELECT id,config FROM jobs WHERE kind='campaign'").fetchall()
        for job in jobs:
            cid = job["id"]
            if (
                cid == exclude
                or json.loads(job["config"]).get("profile") not in HISTORICAL
            ):
                continue
            folder = store.STATE / "campaigns" / store.safe_id(cid)
            if not (folder / "progress.json").exists():
                continue
            state = store.read(folder / "progress.json")
            plan = (
                store.read(folder / "plan.json")
                if (folder / "plan.json").exists()
                else {}
            )
            known = {
                x[0]
                for x in db.execute(
                    "SELECT task FROM research_memory WHERE campaign=?", (cid,)
                )
            }
            for r in state.get("results", []):
                if r["task"] in known:
                    continue
                record_trial(db, cid, plan, r)
        return db.execute("SELECT COUNT(*) FROM research_memory").fetchone()[0]


def prior(plan):
    rows = []
    with store.db() as db:
        for record in db.execute(
            "SELECT campaign,implementation,evidence FROM research_memory WHERE protocol=? ORDER BY campaign,task",
            (protocol(plan),),
        ):
            r = json.loads(record["evidence"])
            if (
                r.get("spec")
                and (r["fold"] == 0 or "research_mode" in plan)
                and r["spec"]["family"] in plan["families"]
            ):
                rows.append(
                    {
                        "spec": r["spec"],
                        "skill": r["skill"],
                        "skill_ci": r.get("skill_ci"),
                        "seconds": r["seconds"],
                        "task": r["task"],
                        "candidate": r["candidate"],
                        "fold": r["fold"],
                        "source": record["campaign"],
                        "exact": record["implementation"] == plan["implementation"],
                        **(
                            {
                                "ensemble_source": {
                                    k: r.get(k)
                                    for k in (
                                        "model",
                                        "context",
                                        "scope",
                                        "start",
                                        "end",
                                        "rows",
                                        "task",
                                        "spec",
                                        "fold",
                                        "decision",
                                        "stack_fit_boundary",
                                        "predictions_sha256",
                                    )
                                }
                                | {"campaign": record["campaign"]}
                            }
                            if plan.get("version") == "adaptive-ensemble/1"
                            and r.get("predictions_sha256")
                            and r.get("decision")
                            else {}
                        ),
                        **(
                            {
                                k: r.get(k)
                                for k in ("finance", "stress_finance", "stress_net")
                            }
                            if "research_mode" in plan
                            else {}
                        ),
                    }
                )
    return rows


def record_trial(db, cid, plan, r):
    evidence = {k: v for k, v in r.items() if k != "finance"}
    evidence["finance"] = {k: v for k, v in r["finance"].items() if k != "curve"}
    db.execute(
        "INSERT OR IGNORE INTO research_memory VALUES(?,?,?,?,?)",
        (
            cid,
            r["task"],
            protocol(plan),
            plan.get("implementation"),
            json.dumps(evidence),
        ),
    )
