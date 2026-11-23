"""Load the original Semantic ST policy for G-Memory's retrieval hook."""

import math
from pathlib import Path

from .runtime_gate import GMemoryExposureGate
from .st_policy import PositiveSTGate, resolve_rule, validate_st_checkpoint


def saved_st_policy(payload):
    calibration = payload.get("training_metadata", {}).get("policy_calibration", {})
    kappa, delta = calibration.get("recommended_kappa"), calibration.get("delta")
    budget = calibration.get("recommended_max_drops")
    if (calibration.get("enabled") is not True or type(budget) is not int or budget not in (0, 1)
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in (kappa, delta))):
        raise ValueError("Semantic ST requires a saved development policy with a zero- or one-drop budget")
    return {"kappa": kappa, "delta": delta, "max_drops": budget}


def st_policy_settings(payload, rule, dataset):
    if resolve_rule(rule, dataset) == "positive_unlimited":
        return {"rule": "positive_unlimited", "kappa": 0., "delta": 0., "max_drops": None}
    return {"rule": "calibrated", **saved_st_policy(payload)}


def load_semantic_st_gate(checkpoint, *, semantic_cache_path, memory_dir=None,
                          deletion_rule="calibrated", dataset=None, **runtime):
    """Return a gate installable with ``memory.set_retrieval_gate(gate)``.

    The host owns the memory lifecycle. Call begin_task/end_task around each
    run and set the actual exposure recipients before the first retrieval.
    """
    checkpoint = Path(checkpoint)
    payload = validate_st_checkpoint(checkpoint)
    settings = st_policy_settings(payload, deletion_rule, dataset)
    gate_type = PositiveSTGate if settings.pop("rule") == "positive_unlimited" else GMemoryExposureGate
    return gate_type.from_checkpoint(checkpoint, mode="learned", semantic_cache_path=semantic_cache_path,
                                     memory_dir=memory_dir, **settings, **runtime)
