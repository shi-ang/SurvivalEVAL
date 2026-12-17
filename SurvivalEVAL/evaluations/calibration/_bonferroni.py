"""Multiple testing across predicted competing causes."""

import math


def bonferroni_p_value(p_value: float, n_causes: int) -> float:
    """Adjust one cause's p-value, preserving NaN for an undefined test."""
    return min(n_causes * p_value, 1.0)


def bonferroni_summary(p_values: dict[int, float]) -> tuple[float, dict[int, float]]:
    """Count all predicted causes, taking the minimum over defined tests."""
    adjusted = {
        cause: bonferroni_p_value(p, len(p_values)) for cause, p in p_values.items()
    }
    global_p = min((p for p in adjusted.values() if math.isfinite(p)), default=math.nan)
    return global_p, adjusted
