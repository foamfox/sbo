"""P1: versioned design contracts; no aerodynamic labels."""
from copy import deepcopy
import itertools
from pathlib import Path
import numpy as np
import pytest

from sbo.config import ConfigurationError, FrozenConfig, load_config
from sbo.design import canonicalize_design, gp_settings
from sbo.geometry import GeometryError, generate_from_config
from sbo.sampling import denormalize, lhs, normalize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mpt_config():
    return load_config(ROOT / "configs/naca4_mpt.yaml")


def test_symmetric_identity_preserves_request(mpt_config):
    a = canonicalize_design([-0., .1, .12], mpt_config)
    b = canonicalize_design([0., .9, .12], mpt_config)
    assert a.design_id == b.design_id and a.x == (0., .5, .12)
    assert a.requested_design != b.requested_design
    assert generate_from_config(mpt_config, a.requested_design).dat_bytes == generate_from_config(mpt_config, b.requested_design).dat_bytes
    c = canonicalize_design([1e-16, .1, .12], mpt_config)
    assert c.x[0] > 0 and c.x[1] == .1 and c.design_id != a.design_id
    xy = generate_from_config(mpt_config, a.x).coordinates
    np.testing.assert_allclose(xy[:161, 0], xy[160:, 0][::-1], atol=1e-12)
    np.testing.assert_allclose(xy[:161, 1], -xy[160:, 1][::-1], atol=1e-12)


def test_mpt_roundtrip_and_empty_shape(mpt_config):
    u = lhs(32, 31101, 3)
    np.testing.assert_allclose(normalize(denormalize(u, mpt_config["design"]["bounds"]), mpt_config["design"]["bounds"]), u, atol=1e-14, rtol=0)
    assert normalize([], mpt_config["design"]["bounds"]).shape == (0, 3)
    assert denormalize(np.empty((0, 3)), mpt_config["design"]["bounds"]).shape == (0, 3)
    with pytest.raises(ValueError):
        normalize(np.empty((0, 2)), mpt_config["design"]["bounds"])


@pytest.mark.parametrize("point", [[.02,.4], [.02,.4,.12,1], [float("nan"),.4,.12], [.1,.4,.12], [0.,0.,.12], [0.,.5,1.]])
def test_invalid_mpt_rejected(mpt_config, point):
    with pytest.raises((GeometryError, ValueError)):
        generate_from_config(mpt_config, point)


def test_wide_corners_have_finite_geometry_or_explicit_failure(mpt_config):
    for point in itertools.product((0., .09), (.1, .9), (.01, .99)):
        try:
            geometry = generate_from_config(mpt_config, point)
        except GeometryError as exc:
            assert "invalid NACA contour" in str(exc)
        else:
            assert np.isfinite(geometry.coordinates).all()


@pytest.mark.parametrize("change", ["legacy_t", "mixed_gp", "bad_version", "wrong_ard", "small_reserve", "duplicate_reference", "unknown", "verification_candidates"])
def test_v2_strict_schema(mpt_config, change):
    data = mpt_config.to_dict()
    if change == "legacy_t": data["design"]["t"] = .12
    if change == "mixed_gp": data["gp"] = deepcopy(data["surrogate"]["settings"])
    if change == "bad_version": data["runtime"]["config_version"] = "9"
    if change == "wrong_ard": data["surrogate"]["settings"]["length_scale_initial"] = [.3,.3]
    if change == "small_reserve": data["budget"]["reserved_final_verification_launches"] = 12
    if change == "duplicate_reference": data["sampling"]["reference_designs"].append([0.,.1,.12])
    if change == "unknown": data["sampling"]["typo"] = 1
    if change == "verification_candidates": data["verification"]["candidate_count"] = 3
    with pytest.raises(ConfigurationError): FrozenConfig(data)


def test_identity_independent_of_model_and_seed(mpt_config):
    data = mpt_config.to_dict()
    data["surrogate"]["settings"]["seed"] += 1
    other = FrozenConfig(data)
    assert other.config_hash != mpt_config.config_hash
    assert canonicalize_design([.02,.4,.12], other).design_id == canonicalize_design([.02,.4,.12], mpt_config).design_id
    assert len(gp_settings(other)["length_scale_initial"]) == 3
