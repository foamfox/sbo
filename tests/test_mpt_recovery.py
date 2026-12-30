"""Bounded solver-failure recovery must not consume labels or change the domain."""
from copy import deepcopy

import numpy as np
import pytest

from test_design_mpt import mpt_config
from sbo.acquisition import candidate_pool, expected_improvement, propose
from sbo.config import ConfigurationError, FrozenConfig
from sbo.design import canonical_units
from sbo.optimizer import _recovery_context
from sbo.sampling import nearest_distances


POLICY = {"method": "ei_backtrack_to_training", "fraction": .5, "max_steps": 3}


def recovery_config(config):
    values = config.to_dict()
    values["acquisition"]["failure_recovery"] = deepcopy(POLICY)
    values["acquisition"].update(sobol_pool_size=16, face_points=8)
    values["acquisition"]["de"].update(maxiter=2, popsize=5, polish=False)
    return FrozenConfig(values)


class Predictor:
    x_train = np.array([[.1, .2, .15], [.3, .8, .2], [0., .5, .12]])

    def predict_normalized(self, x):
        x = np.asarray(x)
        return .005 + .002*x[:, 2] + .0001*x[:, 1], np.full(len(x), .0002)


@pytest.mark.parametrize("key,value", [("fraction", 0), ("fraction", 1), ("fraction", float("nan")),
                                       ("max_steps", 0), ("max_steps", True), ("method", "penalty_cd")])
def test_recovery_schema_strict(mpt_config, key, value):
    values = recovery_config(mpt_config).to_dict()
    values["acquisition"]["failure_recovery"][key] = value
    with pytest.raises(ConfigurationError):
        FrozenConfig(values)


def test_recovery_is_deterministic_original_ei_and_excludes_reserved(mpt_config):
    config = recovery_config(mpt_config)
    model = Predictor()
    failed = np.array([.25, 1., 0.])
    midpoints = canonical_units((model.x_train + failed)/2, config)
    excluded = np.vstack([model.x_train, failed, midpoints[0]])  # reserved coordinate, no label
    kwargs = dict(f_best=.006, recovery_from=failed, recovery_step=1)
    first = propose(model, config, excluded, **kwargs)
    assert first == propose(model, config, excluded, **kwargs)
    assert first["reason"] == "failed_solve_backtracking"
    assert first["source"] == "recovery_pool" and not first["de"]["attempted"]
    legal = midpoints[nearest_distances(midpoints, excluded) >= .001]
    mu, sigma = model.predict_normalized(legal)
    scores = expected_improvement(mu, sigma, .006, config["acquisition"]["xi"])
    np.testing.assert_allclose(first["u"], legal[np.argmax(scores)], atol=1e-14)
    assert first["ei"] == pytest.approx(scores.max())
    assert first["failure_recovery"]["candidate_count"] == len(legal)
    assert first["new_solver_launches"] == 0 and not first["holdout_labels_used"]
    # The global domain/pool still includes both thickness extremes.
    pool = candidate_pool(config, 1)
    assert pool[:, 2].min() == 0 and pool[:, 2].max() == 1


def test_recovery_chain_resumes_and_is_bounded(mpt_config):
    config = recovery_config(mpt_config)
    first = {"status": "failed", "m": .02, "p": .9, "t": .01}
    context = _recovery_context([first], config)
    assert context["recovery_step"] == 1
    history = [first]
    for step in (1, 2, 3):
        assert _recovery_context(deepcopy(history), config) == context
        history.append({**first, "failure_recovery": {"origin_u": context["recovery_from"], "step": step}})
        context = _recovery_context(history, config)
        if step < 3:
            assert context["recovery_step"] == step + 1
    assert context == {}  # global search resumes, never a fourth backtrack
    assert _recovery_context([first], mpt_config) == {}  # historical policy unchanged
    assert _recovery_context([{**first, "status": "success"}], config) == {}
    with pytest.raises(ValueError, match="bounded"):
        propose(Predictor(), config, [], f_best=.006, recovery_from=[.2, 1., 0.], recovery_step=4)


def test_exhausted_recovery_returns_to_global_pool(mpt_config):
    config = recovery_config(mpt_config)
    model = Predictor()
    failed = np.array([.25, 1., 0.])
    excluded = np.vstack([model.x_train, failed, (model.x_train + failed)/2])
    result = propose(model, config, excluded, f_best=.006, recovery_from=failed, recovery_step=1)
    assert "recovery_exhausted:using_global_search" in result["diagnostics"]
    assert result["source"] != "recovery_pool" and result["min_excluded_distance"] >= .001
