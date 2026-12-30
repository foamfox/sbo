"""Versioned physical design identity, independent of optimizer settings."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import numpy as np


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def is_mpt(config):
    return config["runtime"]["config_version"] == "2.0"


def gp_settings(config):
    return config["surrogate"]["settings"] if is_mpt(config) else config["gp"]


def vector(row, config):
    return [row[key] for key in config["design"]["variables"]]


def unit_vector(row, config):
    return [row["u_" + key] for key in config["design"]["variables"]]


def initial_training_count(config):
    return (config["sampling"]["initial_lhs_points"] + len(config["sampling"]["reference_designs"])
            if is_mpt(config) else config["doe"]["initial_points"] + 1)


@dataclass(frozen=True)
class DesignSpec:
    variables: tuple
    bounds: tuple
    baseline: tuple
    canonicalization: str
    generator_version: str
    fixed_t: float | None = None

    @classmethod
    def from_config(cls, config):
        d = config["design"]
        return cls(tuple(d["variables"]), tuple(tuple(b) for b in d["bounds"]), tuple(d["baseline"]),
                   d.get("canonicalization", "legacy-v1"), config["geometry"]["generator_version"], d.get("t"))


@dataclass(frozen=True)
class DesignRecord:
    requested_design: tuple
    x: tuple
    u: tuple
    design_id: str
    design_space_hash: str
    schema_version: str

    def to_dict(self):
        return asdict(self)


def canonicalize_design(values, spec):
    if not isinstance(spec, DesignSpec):
        spec = DesignSpec.from_config(spec)
    if spec.variables not in (("m", "p"), ("m", "p", "t")):
        raise ValueError("unsupported design variable order")
    d = len(spec.variables)
    bounds = np.asarray(spec.bounds, dtype=float)
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.shape != (d,):
        raise ValueError(f"design must contain exactly {spec.variables}")
    if any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("boolean design parameters are not supported")
    x = raw.astype(float)
    if bounds.shape != (d, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("finite increasing bounds required")
    if not np.isfinite(x).all() or np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
        raise ValueError("design outside configured bounds or nonfinite")
    requested = tuple(x.tolist())
    if d == 3:
        if spec.canonicalization != "naca4-symmetric-p05-v1":
            raise ValueError("unsupported canonicalization")
        if x[0] == 0:
            x[0], x[1] = 0., .5
        if not bounds[1, 0] <= x[1] <= bounds[1, 1]:
            raise ValueError("canonical p=.5 must lie inside bounds")
        identity = {"family": "naca4", "generator_version": spec.generator_version,
                    "canonicalization": spec.canonicalization, "parameters": [v.hex() for v in x]}
    else:
        identity = [float(v).hex() for v in (*x, spec.fixed_t)]
    space = {"variables": spec.variables, "bounds": spec.bounds, "canonicalization": spec.canonicalization}
    return DesignRecord(requested, tuple(x.tolist()), tuple(((x - bounds[:, 0]) / np.diff(bounds).ravel()).tolist()),
                        _hash(identity), _hash(space), "2.0" if d == 3 else "1.0")


def canonical_units(points, config):
    from .sampling import denormalize
    physical = denormalize(points, config["design"]["bounds"])
    return np.asarray([canonicalize_design(p, config).u for p in physical], dtype=float).reshape(-1, len(config["design"]["variables"]))
