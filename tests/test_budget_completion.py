# Copyright (C) 2026 Bader Alissaei / VaultBytes Innovations Ltd
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A PASS needs the whole budget: CMA-ES ending early must not hide a bug (false PASS up to 0.7.0)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from fhe_oracle import AutoOracle, FHEOracle, check
from fhe_oracle.adaptive import AdaptiveConfig
from fhe_oracle.cli import main
from fhe_oracle.hybrid import run_hybrid
from fhe_oracle.preactivation import PreactivationOracle, PreactivationResult
from fhe_oracle.report import to_json, to_markdown
from fhe_oracle.subspace import SubspaceOracle

BOUNDS = [(-3.0, 3.0)] * 4
SEEDS = range(40)
N = 500


def _plain(x):
    return float(sum(v * v for v in x))


def _face(share):
    return lambda x: x[0] > 3.0 - 6.0 * share


def _inner(share):
    half = 3.0 * share ** 0.5  # a square in (x0, x1), away from the box centre, faces and corners
    return lambda x: abs(x[0] - 1.2) < half and abs(x[1] + 1.2) < half


def _buggy(hit, background):
    return lambda x: _plain(x) + background(x) + (1.0 if hit(x) else 0.0)


BACKGROUNDS = {
    "zero": lambda x: 0.0,
    "constant 1e-7": lambda x: 1e-7,
    "varying 1e-7": lambda x: 1e-7 * abs(np.sin(1e4 * float(np.dot(x, [1.0, 2.0, 3.0, 4.0])))),
}


def _oracle(fhe=_plain, **kwargs):
    kwargs.setdefault("input_bounds", BOUNDS)
    return FHEOracle(plaintext_fn=_plain, fhe_fn=fhe, input_dim=4, **kwargs)


def _random_finds(hit, seed):
    return any(hit(x) for x in np.random.default_rng(seed).uniform(-3.0, 3.0, size=(N, 4)))


def test_reported_false_pass():
    fhe = _buggy(lambda x: x[0] > 2.5, BACKGROUNDS["zero"])  # 1/12 of the box
    results = [_oracle(fhe, seed=s).run(n_trials=N) for s in SEEDS]
    assert [r.verdict for r in results] == ["FAIL"] * 40
    assert {r.evals_completed for r in results} == {N}


# A 2% bug is found by 500 uniform samples with probability 0.99996, and by the 150 of the random floor alone
# with 0.95; for 1/60 of the box (x[0] > 2.9) the floor's figure is 0.92. The lower limits allow for the second
# case, when CMA-ES spends the rest on background error.
@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("share, least", [(0.08, 40), (0.05, 39), (0.02, 36), (1 / 60, 34)])
@pytest.mark.parametrize("region", [_face, _inner])
@pytest.mark.parametrize("tool", ["fheoracle", "restarts", "autooracle"])
def test_detection_against_uniform_random(tool, region, share, least, background):
    hit = region(share)
    fhe = _buggy(hit, BACKGROUNDS[background])
    if tool == "autooracle":
        results = [AutoOracle(_plain, fhe, BOUNDS).run(n_trials=N, seed=s) for s in SEEDS]
    else:
        restarts = 3 if tool == "restarts" else 0
        results = [_oracle(fhe, seed=s, restarts=restarts).run(n_trials=N) for s in SEEDS]
    assert all(r.evals_requested == r.evals_completed == N for r in results)
    found = sum(r.verdict == "FAIL" for r in results)
    by_random = sum(_random_finds(hit, s) for s in SEEDS)
    assert by_random == 40
    assert found >= least, f"{tool} found it on {found}/40 seeds, uniform random on {by_random}/40"


@pytest.mark.parametrize("kwargs", [
    {}, {"random_floor": 0.0}, {"restarts": 2}, {"restarts": 2, "bipop": True, "random_floor": 0.0},
    {"adaptive": True}, {"diversity_injection": True}, {"separable": True}, {"batch_fhe_fn": lambda xs: [_plain(x) for x in xs]},
])
def test_flat_scores_spend_the_whole_budget_inside_the_box(kwargs):
    events = []
    r = _oracle(seed=3, on_evaluation=events.append, **kwargs).run(n_trials=200)
    searched = [e["x"] for e in events if e["kind"] == "search"]
    assert r.verdict == "PASS"
    assert len(searched) == r.n_trials == r.evals_requested == r.evals_completed == 200
    assert np.all(np.abs(searched) <= 3.0)
    assert r.random_topup_evals > 0 and r.cma_stop_reason


def test_full_cma_run_needs_no_topup():
    r = _oracle(lambda x: _plain(x) * 1.001, seed=1).run(n_trials=120, threshold=1.0)
    assert (r.evals_completed, r.random_topup_evals, r.cma_stop_reason) == (120, 0, None)


def test_without_bounds_an_early_stop_is_reported_and_never_a_pass():
    with pytest.warns(RuntimeWarning, match=r"stopped early \(.+\) after 8 of 500"):
        r = _oracle(input_bounds=None, seed=0).run(n_trials=N)
    assert r.verdict == "INCONCLUSIVE"
    assert (r.evals_requested, r.evals_completed) == (N, 8)
    assert "500 requested, 8 completed" in to_markdown(r) and "CMA-ES stopped early" in to_markdown(r)
    assert json.loads(to_json(r))["evals_completed"] == 8
    assert "trials=8/500" in repr(r)


def test_without_bounds_a_violation_is_still_a_fail():
    with pytest.warns(RuntimeWarning):
        r = _oracle(lambda x: _plain(x) + 1.0, input_bounds=None, seed=0).run(n_trials=N)
    assert r.verdict == "FAIL" and r.evals_completed < N


@pytest.mark.parametrize("bounds", [None, BOUNDS])
def test_allow_early_stop_is_an_explicit_choice(bounds):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = _oracle(input_bounds=bounds, seed=0, allow_early_stop=True).run(n_trials=N)
    assert r.verdict == "PASS" and r.evals_completed < N and r.random_topup_evals == 0
    assert "the rest of the budget was not spent" in to_markdown(r)


def test_adaptive_early_stop_on_a_violation_spends_no_more():
    r = _oracle(lambda x: _plain(x) + 1.0, seed=0, random_floor=0.0, adaptive=True,
                adaptive_config=AdaptiveConfig()).run(n_trials=N)
    assert r.verdict == "FAIL" and r.adaptive_stop_reason == "early_stop_fail_found"
    assert r.evals_completed < N


def test_adaptive_does_not_stop_on_a_score_that_is_no_violation():
    same = FHEOracle(lambda x: [1.0, 0.999], lambda x: [1.0, 0.999], 4, BOUNDS, seed=0, adaptive=True,
                     multi_output=True, multi_output_mode="combined").run(n_trials=N)
    assert (same.verdict, same.evals_completed) == ("PASS", N)
    fhe = _buggy(_face(0.08), BACKGROUNDS["zero"])
    pre = PreactivationOracle(np.eye(2, 4), np.zeros(2), _plain, fhe, BOUNDS)
    r = pre.run(budget=N, seeds=[0], threshold=0.01, adaptive=True)[0]
    assert (r.verdict, r.evals_completed) == ("FAIL", N)


def test_hybrid_does_not_turn_an_incomplete_leg_into_a_pass():
    with pytest.warns(RuntimeWarning):
        r = run_hybrid(plaintext_fn=_plain, fhe_fn=_plain, input_dim=4, random_floor=0.0,
                       data=np.zeros((5, 4)), oracle_budget=100, empirical_budget=20)
    assert r.verdict == "INCONCLUSIVE"


def test_preactivation_and_subspace_complete_their_budget():
    W, b = np.eye(2, 4), np.zeros(2)
    pre = PreactivationOracle(W=W, b=b, plaintext_fn=_plain, fhe_fn=_plain, input_bounds=BOUNDS)
    p = pre.run(budget=60, seeds=[0], threshold=0.01)[0]
    assert (p.verdict, p.evals_requested, p.evals_completed) == ("PASS", 60, 60)
    calls = []
    s = SubspaceOracle(_plain, lambda x: calls.append(1) or _plain(x), BOUNDS, subspace_dim=2).run(n_trials=200)
    assert s.verdict == "PASS" and s.evals_requested == s.evals_completed == s.n_trials == 200


def test_preactivation_result_short_of_its_budget_is_inconclusive():
    kw = dict(seed=0, max_error=0.0, x=[0.0], z=[0.0], clip_distance=0.0, n_trials=5,
              evals_requested=9, evals_completed=5)
    assert PreactivationResult(**kw).apply_threshold(0.1).verdict == "INCONCLUSIVE"
    assert PreactivationResult(**kw, early_stop_allowed=True).apply_threshold(0.1).verdict == "PASS"
    assert PreactivationResult(**{**kw, "max_error": 1.0}).apply_threshold(0.1).verdict == "FAIL"


def test_check_reports_counts():
    out = check(_plain, _plain, BOUNDS, n_trials=100, seed=0)
    assert out.oracle_result.verdict == "PASS"
    assert "**Evaluations:** 100 requested, 100 completed" in out.report


def test_cli_exits_2_when_inconclusive(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import fhe_oracle.cli as cli
    model = tmp_path / "m.py"
    model.write_text("plaintext_fn = fhe_fn = lambda x: 0.0\ninput_bounds = [(-1.0, 1.0)] * 2\n")
    for verdict, code in (("PASS", 0), ("FAIL", 1), ("INCONCLUSIVE", 2)):
        fake = SimpleNamespace(report="", oracle_result=SimpleNamespace(verdict=verdict))
        monkeypatch.setattr(cli, "check", lambda *a, _r=fake, **k: _r)
        assert main(["check", str(model)]) == code
