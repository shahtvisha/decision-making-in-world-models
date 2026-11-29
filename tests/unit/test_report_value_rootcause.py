"""The pre-registered reading of the value root-cause experiment (docs/value_rootcause_spec.md)."""

from scripts.report_value_rootcause import reading

CELLS = ("D_EXP", "SYM_EXP", "SYM_UNI", "SYM_DENSE", "AE_EXP", "AE_UNI", "AE_DENSE")


def summary(means: dict[str, float], ci_lower: dict[str, float] | None = None) -> dict:
    """Synthetic summary: TestAll greedy-optimality means, and CI lower bounds of the difference to AE_EXP."""
    ci_lower = ci_lower or {}
    heads = {c: {"test_all": {"greedy_optimal": {"mean": means[c]}}} for c in CELLS}
    diff = {c: {"test_all": {"greedy_optimal": {"ci95": [ci_lower.get(c, means[c] - means["AE_EXP"] - 0.01), 1.0]}}}
            for c in CELLS}
    return {"heads": heads, "minus_AE_EXP": diff}


BASE = {"D_EXP": 1.0, "AE_EXP": 0.5, "AE_UNI": 0.55, "AE_DENSE": 0.6}


def test_representation_reading():
    r = reading(summary({**BASE, "SYM_EXP": 0.95, "SYM_UNI": 0.96, "SYM_DENSE": 0.99}), 0.9)
    assert any(f.startswith("representation") for f in r["findings"])
    assert not any(f.startswith("layout generalization") for f in r["findings"])


def test_label_distribution_and_quantity_readings():
    r = reading(summary({**BASE, "SYM_EXP": 0.6, "SYM_UNI": 0.93, "SYM_DENSE": 0.97}), 0.9)
    assert any(f.startswith("label distribution") for f in r["findings"])
    r = reading(summary({**BASE, "SYM_EXP": 0.6, "SYM_UNI": 0.7, "SYM_DENSE": 0.95}), 0.9)
    assert any(f.startswith("label quantity") for f in r["findings"])


def test_layout_generalization_reading():
    r = reading(summary({**BASE, "SYM_EXP": 0.6, "SYM_UNI": 0.62, "SYM_DENSE": 0.7}), 0.9)
    assert r["findings"] == ["layout generalization of the MLP limits the head (SYM fails even with DENSE labels)"]


def test_mean_above_threshold_but_ci_touching_zero_is_not_sufficient():
    r = reading(summary({**BASE, "SYM_EXP": 0.92, "SYM_UNI": 0.93, "SYM_DENSE": 0.95}, {"SYM_EXP": -0.01}), 0.9)
    assert r["sufficient"]["SYM_EXP"] is False


def test_failed_sanity_blocks_interpretation():
    r = reading(summary({**BASE, "D_EXP": 0.9, "SYM_EXP": 0.95, "SYM_UNI": 0.96, "SYM_DENSE": 0.99}), 0.9)
    assert len(r["findings"]) == 1 and r["findings"][0].startswith("SANITY FAILED")
