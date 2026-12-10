"""Paired comparisons on a declared mechanism scale and observation window."""

from ..records import MultiscaleRun, ScaleMeasurement
from ..validation import text
from ._validation import sequence
from .confirmation import exact_effect_summary


def condition_key(condition):
    if not isinstance(condition, dict):
        raise ValueError("condition must be an object of named factors")
    return tuple(sorted((text(k, "factor"), text(v, "factor level")) for k, v in condition.items()))


def validate_measurement(run, row):
    if not isinstance(run, MultiscaleRun) or run.run_id != row.run_id:
        raise ValueError("a scale measurement requires its preceding 0.2 run")
    if run.evidence_role == "native_rl" and row.mechanism_scale == "intergenerational_evolution":
        raise ValueError("a within-agent RL trajectory cannot measure intergenerational evolution")


def _paired_table(records, metric, conditions, units):
    text(metric, "metric")
    units = tuple(sequence(units, "units"))
    for unit in units:
        text(unit, "unit_id")
    if not units or len(set(units)) != len(units):
        raise ValueError("expected independent units must be nonempty and unique")
    levels = {condition_key(condition) for condition in conditions}
    runs, members, cells, histories = {}, {}, {}, {}
    support = None
    for row in records:
        if isinstance(row, MultiscaleRun):
            if row.run_id in runs or row.unit_id in members or row.unit_id not in units:
                raise ValueError("unexpected or duplicate experimental unit or run")
            if row.system_kind == "engineered_adaptive_system" and row.seed is None:
                raise ValueError("paired engineering units require independent seeds")
            runs[row.run_id] = row
            members[row.unit_id] = row
            continue
        if not isinstance(row, ScaleMeasurement):
            raise ValueError("paired inference requires explicit protocol 0.2 measurements")
        run = runs.get(row.run_id)
        validate_measurement(run, row)
        key = condition_key(row.condition)
        if row.metric != metric or key not in levels:
            continue
        if row.history_sha256 is None or row.value is None:
            raise ValueError("paired observations require an observed value and common history")
        definition = {
            "study_id": run.study_id,
            "system_kind": run.system_kind,
            "evidence_role": run.evidence_role,
            "system_name": run.system_name,
            "environment_name": run.environment_name,
            "mechanism_scale": row.mechanism_scale,
            "clock": row.clock,
            "metric": metric,
            "unit": row.unit,
            "boundary": row.boundary,
            "start": row.start,
            "stop": row.stop,
        }
        if support is None:
            support = definition
        if definition != support:
            raise ValueError("paired measurements differ in study, scale, clock, unit or window")
        if histories.setdefault(run.unit_id, row.history_sha256) != row.history_sha256:
            raise ValueError("paired arms do not share the same prehistory")
        cell = (run.unit_id, key)
        if cell in cells:
            raise ValueError("duplicate condition for an experimental unit")
        cells[cell] = row.value
    if any((unit, key) not in cells for unit in units for key in levels):
        raise ValueError("each expected unit requires every selected condition")
    seeds = [run.seed for run in members.values() if run.seed is not None]
    if len(set(seeds)) != len(seeds):
        raise ValueError("independent units cannot reuse a seed")
    values = [[cells[unit, condition_key(c)] for c in conditions] for unit in units]
    return support, units, values


def _report(units, effects):
    return {"effects": dict(zip(units, effects)), **exact_effect_summary(effects)}


def compare_measurements(records, *, metric, control, treatment, units):
    """Treatment minus control, changing one factor on common support."""
    condition_key(control)
    condition_key(treatment)
    if control.keys() != treatment.keys() or sum(control[k] != treatment[k] for k in control) != 1:
        raise ValueError("a simple contrast must change exactly one named factor")
    support, units, rows = _paired_table(records, metric, [control, treatment], units)
    return {
        "support": support,
        "control": control,
        "treatment": treatment,
        **_report(units, [t - c for c, t in rows]),
    }


def factorial_effects(records, *, units):
    """Estimate reset effects under both learning policies and their interaction."""
    conditions = [
        {"carry": carry, "learning": learning}
        for learning in ("freeze", "continue")
        for carry in ("retain", "reset")
    ]
    support, units, rows = _paired_table(records, "mean_reward", conditions, units)
    if (
        support["evidence_role"],
        support["mechanism_scale"],
        support["clock"],
        support["unit"],
    ) != ("native_rl", "real_time_control", "interaction", "reward/interaction"):
        raise ValueError("carry factorial requires an interaction-scale native reward endpoint")
    frozen = [b - a for a, b, _, _ in rows]
    continued = [d - c for _, _, c, d in rows]
    return {
        "support": support,
        "reset_under_freeze": _report(units, frozen),
        "reset_under_continue": _report(units, continued),
        "interaction": _report(units, [c - f for c, f in zip(continued, frozen)]),
    }
