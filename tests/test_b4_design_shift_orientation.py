"""B4: the design shift must not depend on arm labels.

Fault (silent): the design-bias column of the GLS design matrix was +1 on every
contrast of a non-reference-design study. Contrasts are formed against the first arm
by arm id, so the sign of the shift was taken from arm-id order: relabelling the arms
of a study (same data, same treatments) reversed the direction of the shift and moved
the estimates. The fix orients the shift by treatment: within a study the
lowest-sorted treatment carries no shift and every other arm carries it.

Reference values are written independently in R (``tests/r_reference/b4_reference.R``,
metafor ``rma.mv``; the same script and JSON are used by nma_pool) and stored in
``tests/r_reference/b4_reference.json``. Each fit is run with the original arm ids and
with the arm ids reversed; both must match the same values. The random-effects case
also guards the existing tau2/2 multi-arm block (``_random_effects_block``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bias_nma_adv.data import EvidenceDataset
from bias_nma_adv.model import AdvancedBiasAdjustedNMAPooler

REF = json.loads(
    (Path(__file__).resolve().parent / "r_reference" / "b4_reference.json").read_text(
        encoding="utf-8"
    )
)
FLAT = 1e6  # bias prior sd standing in for the flat prior used by the R reference
LABELS = ["original_arm_ids", "reversed_arm_ids"]


def build(reverse: bool, all_rct: bool = False) -> EvidenceDataset:
    d = EvidenceDataset()
    rows = REF["continuous_arms"]
    for sid in sorted({r["study"] for r in rows}):
        study_rows = [r for r in rows if r["study"] == sid]
        d.add_study(sid, "rct" if all_rct else study_rows[0]["design"])
        ordered = sorted(r["arm_id"] for r in study_rows)
        relabel = dict(zip(ordered, reversed(ordered))) if reverse else {}
        for r in study_rows:
            arm_id = relabel.get(r["arm_id"], r["arm_id"])
            d.add_arm(sid, arm_id, r["treatment"], int(r["n"]))
            d.add_outcome_ad(sid, arm_id, "o", "continuous", r["mean"], r["se"])
    return d


def fit(reverse: bool, random_effects: bool):
    pooler = AdvancedBiasAdjustedNMAPooler(
        hksj=False, down_weight=False, random_effects=random_effects, exact_binomial=False
    )
    return pooler.fit(build(reverse), "o", "A", reference_design="rct", bias_prior_sd=FLAT)


@pytest.mark.parametrize("reverse", [False, True], ids=LABELS)
def test_fixed_effect_design_shift_matches_r(reverse: bool) -> None:
    res = fit(reverse, random_effects=False)
    ref = REF["bias_fe_flat_metafor"]
    assert res.design_biases["nrs"] == pytest.approx(ref["shift_nrs"], abs=1e-6)
    assert res.design_biases_ses["nrs"] == pytest.approx(ref["shift_nrs_se"], abs=1e-6)
    for t in ("B", "C"):
        assert res.treatment_effects[t] == pytest.approx(ref["effects"][t], abs=1e-6)
        assert res.treatment_ses[t] == pytest.approx(ref["ses"][t], abs=1e-6)


@pytest.mark.parametrize("reverse", [False, True], ids=LABELS)
def test_random_effects_design_shift_matches_r_reml(reverse: bool) -> None:
    res = fit(reverse, random_effects=True)
    ref = REF["bias_re_reml_metafor"]
    assert res.tau_method == "REML"
    for design in ("rct", "nrs"):
        assert res.taus[design] == pytest.approx(ref["tau"], abs=1e-4)
    assert res.design_biases["nrs"] == pytest.approx(ref["shift_nrs"], abs=1e-4)
    for t in ("B", "C"):
        assert res.treatment_effects[t] == pytest.approx(ref["effects"][t], abs=1e-4)


def test_design_specific_contrast_is_antisymmetric() -> None:
    """contrast(a, b, design=d) must equal -contrast(b, a, design=d).

    The fitted shift is carried by the higher-sorted treatment of a study, so in a
    two-arm study of design d the shift enters B - A with +1 and A - B with -1.
    """
    res = fit(False, random_effects=False)
    ref = REF["bias_fe_flat_metafor"]
    ba = res.contrast("B", "A", design="nrs")[0]
    assert ba == pytest.approx(ref["effects"]["B"] + ref["shift_nrs"], abs=1e-6)
    for a, b in (("B", "A"), ("C", "A"), ("C", "B")):
        ab, se_ab, _, _ = res.contrast(a, b, design="nrs")
        rev, se_rev, _, _ = res.contrast(b, a, design="nrs")
        assert rev == pytest.approx(-ab, abs=1e-9), (a, b)
        assert se_rev == pytest.approx(se_ab, abs=1e-9), (a, b)


def test_kenward_roger_ses_do_not_depend_on_baseline_arm() -> None:
    """The Kenward-Roger-style SE correction differentiated M = V + tau2 * I.

    M carries the tau2/2 multi-arm block, so dM/dtau2 is that block, not the identity.
    With every study an RCT there is no design shift: only the random-effects part
    can move the SEs when the baseline arm changes.
    """
    pooler = AdvancedBiasAdjustedNMAPooler(
        hksj=False, down_weight=False, random_effects=True, exact_binomial=False
    )
    a = pooler.fit(build(False, all_rct=True), "o", "A", reference_design="rct", bias_prior_sd=FLAT)
    b = pooler.fit(build(True, all_rct=True), "o", "A", reference_design="rct", bias_prior_sd=FLAT)
    ref = REF["core_reml_metafor"]
    assert a.taus["rct"] == pytest.approx(ref["tau"], abs=1e-4)
    assert b.taus["rct"] == pytest.approx(ref["tau"], abs=1e-4)
    for t in ("B", "C"):
        assert a.treatment_effects[t] == pytest.approx(ref["effects"][t], abs=1e-4)
        assert b.treatment_effects[t] == pytest.approx(a.treatment_effects[t], abs=1e-6)
        assert b.treatment_ses[t] == pytest.approx(a.treatment_ses[t], abs=1e-6)
        # the correction may only widen the REML model-based SE
        assert a.treatment_ses[t] >= ref["ses"][t] - 1e-6


def test_mcmc_log_posterior_does_not_depend_on_baseline_arm() -> None:
    """BayesianNMAMCMCSampler used tau2 * I on a study's contrasts (no tau2/2 off-diagonal).

    One 3-arm study (A, B, C), same arm data and the same parameters, written with
    baseline A and with baseline B. The two contrast vectors are a unimodular linear
    map of each other, so the log posterior must be identical.
    """
    from types import SimpleNamespace

    import numpy as np

    from bias_nma_adv.bayesian import BayesianNMAMCMCSampler

    mean = {"A": 1.0, "B": 1.6, "C": 2.3}
    var = {"A": 0.01, "B": 0.02, "C": 0.015}

    def contrasts(base: str):
        others = [t for t in ("A", "B", "C") if t != base]
        y = np.array([mean[t] - mean[base] for t in others])
        v = np.full((2, 2), var[base]) + np.diag([var[t] for t in others])
        x = np.zeros((2, 2))  # columns: trt_B, trt_C (reference A)
        for i, t in enumerate(others):
            for trt, sign in ((t, 1.0), (base, -1.0)):
                if trt != "A":
                    x[i, ("B", "C").index(trt)] += sign
        return y, x, v

    sampler = BayesianNMAMCMCSampler()
    beta = np.array([0.5, 1.2])
    taus = np.array([0.4])
    block = [SimpleNamespace(y=np.zeros(2), design="rct")]
    p = np.zeros((2, 2))
    mu = np.zeros(2)
    lp = {}
    for base in ("A", "B"):
        y, x, v = contrasts(base)
        lp[base] = sampler._log_posterior(beta, taus, y, x, v, block, {"rct": 0}, p, mu)  # noqa: SLF001
    assert lp["B"] == pytest.approx(lp["A"], abs=1e-10)


@pytest.mark.parametrize("random_effects", [False, True])
def test_design_shift_does_not_depend_on_arm_labels(random_effects: bool) -> None:
    a, b = fit(False, random_effects), fit(True, random_effects)
    assert a.design_biases["nrs"] > 0.0
    assert b.design_biases["nrs"] == pytest.approx(a.design_biases["nrs"], abs=1e-6)
    for t in ("B", "C"):
        assert b.treatment_effects[t] == pytest.approx(a.treatment_effects[t], abs=1e-6)
        assert b.treatment_ses[t] == pytest.approx(a.treatment_ses[t], abs=1e-6)
