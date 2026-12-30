"""Seeded unit-square sampling; distances use fixed bounds, never fitted scales.

SciPy 1.14.1 qmc.LatinHypercube/Sobol supply the initial designs. Replacement
points are maximin candidates and do not retain the strict Latin property.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc


def _points(values, dimension=None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if dimension is None:
        dimension = array.shape[1] if array.ndim == 2 else 2
    if array.size == 0:
        if array.ndim not in (1, 2) or (array.ndim == 2 and array.shape[1] != dimension):
            raise ValueError("incorrect empty point dimension")
        return np.empty((0, dimension))
    if array.ndim != 2 or array.shape[1] != dimension or not np.isfinite(array).all():
        raise ValueError(f"points must be finite Nx{dimension} coordinates")
    return array


def _bounds(bounds):
    limits = np.asarray(bounds, dtype=float)
    if limits.ndim != 2 or limits.shape[1] != 2 or not len(limits) or not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("finite increasing variable bounds required")
    return limits


def normalize(points, bounds) -> np.ndarray:
    limits = _bounds(bounds)
    array = _points(points, len(limits))
    if np.any(array < limits[:, 0]) or np.any(array > limits[:, 1]):
        raise ValueError("design outside fixed bounds")
    return (array - limits[:, 0]) / (limits[:, 1] - limits[:, 0])


def denormalize(points, bounds) -> np.ndarray:
    limits = _bounds(bounds)
    array = _points(points, len(limits))
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("unit coordinates outside [0,1]")
    return limits[:, 0] + array * (limits[:, 1] - limits[:, 0])


def lhs(count: int, seed: int, dimension: int = 2) -> np.ndarray:
    if type(count) is not int or count <= 0 or type(dimension) is not int or dimension <= 0:
        raise ValueError("positive integer sample count and dimension required")
    return qmc.LatinHypercube(d=dimension, scramble=True, seed=seed).random(count)


def sobol(count: int, seed: int, *, scramble: bool = True, dimension: int = 2) -> np.ndarray:
    if type(count) is not int or count <= 0 or count & (count - 1):
        raise ValueError("Sobol count must be a positive power of two")
    return qmc.Sobol(d=dimension, scramble=scramble, seed=seed).random_base2(count.bit_length() - 1)


def nearest_distances(points, excluded) -> np.ndarray:
    candidates = _points(points)
    occupied = _points(excluded, candidates.shape[1])
    return cdist(candidates, occupied).min(axis=1) if len(occupied) else np.full(len(candidates), np.inf)


def distance_filter(points, excluded, minimum: float) -> np.ndarray:
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("positive finite distance threshold required")
    points = _points(points)
    accepted, occupied = [], _points(excluded, points.shape[1]).tolist()
    for point in points:
        if nearest_distances([point], occupied)[0] >= minimum:
            accepted.append(point.tolist())
            occupied.append(point.tolist())
    return _points(accepted, points.shape[1])


def maximin(excluded, rng: np.random.Generator, minimum: float, *, pool_size: int = 4096, dimension: int | None = None) -> list[float]:
    if pool_size <= 0 or not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("positive pool size and distance threshold required")
    occupied = _points(excluded, dimension)
    pool = rng.random((pool_size, occupied.shape[1]))
    distance = nearest_distances(pool, occupied)
    index = int(np.argmax(distance))
    if distance[index] < minimum:
        raise RuntimeError("no replacement satisfies minimum distance")
    return pool[index].tolist()


def initial_plan(config, *, excluded=None) -> dict[str, Any]:
    """Reserve both coordinate sets before the first launch; no labels are stored."""
    if config["runtime"]["config_version"] == "2.0":
        return initial_mpt_plan(config, excluded=excluded)
    settings, bounds = config["doe"], config["design"]["bounds"]
    if settings["method"] != "latin_hypercube" or settings["replacement_method"] != "maximin":
        raise ValueError("M2 supports latin_hypercube with maximin replacement")
    if not all(settings[name] for name in ("include_baseline", "reserve_holdout_coordinates",
        "seal_holdout_labels_until_final_verification", "reuse_accepted_preflight_baseline")):
        raise ValueError("M2 requires baseline reuse and sealed reserved holdout")
    if settings["initial_points"] <= 0 or settings["holdout_points"] <= 0:
        raise ValueError("positive training and holdout quotas required")
    if not np.isfinite(settings["min_normalized_distance"]) or settings["min_normalized_distance"] <= 0:
        raise ValueError("positive finite normalized distance required")
    rng = np.random.default_rng(settings["seed"])
    occupied = normalize([config["design"]["baseline"]], bounds).tolist()
    for point in _points([] if excluded is None else excluded):
        if np.any(point < 0) or np.any(point > 1):
            raise ValueError("excluded coordinates outside the unit square")
        if nearest_distances([point], occupied)[0] > 1e-14:
            occupied.append(point.tolist())
    raw = {"holdout": lhs(settings["holdout_points"], settings["holdout_seed"]),
           "train": lhs(settings["initial_points"], settings["seed"])}
    slots, strict = [], {"train": True, "holdout": True}
    # Reserve holdout first; both independent seeds remain fixed.
    for split in ("holdout", "train"):
        for index, proposed in enumerate(raw[split]):
            point = proposed.tolist()
            method = "lhs"
            if nearest_distances([point], occupied)[0] < settings["min_normalized_distance"]:
                point = maximin(occupied, rng, settings["min_normalized_distance"])
                method, strict[split] = "maximin", False
            occupied.append(point)
            slots.append({"slot_id": f"{split}_{index + 1:02d}", "split": split,
                          "u": point, "design": denormalize([point], bounds)[0].tolist(),
                          "method": method, "generation": 0, "eval_id": None, "status": "planned", "history": []})
    return {"slots": slots, "excluded": occupied, "rng_state": deepcopy(rng.bit_generator.state),
            "strict_lhs": strict, "seeds": {"train": settings["seed"], "holdout": settings["holdout_seed"]},
            "holdout_labels_sealed": True}


def replace_slot(plan: dict, slot: dict, config) -> None:
    rng = np.random.default_rng()
    rng.bit_generator.state = deepcopy(plan["rng_state"])
    point = maximin(plan["excluded"], rng, config["doe"]["min_normalized_distance"])
    slot["history"].append({key: deepcopy(slot[key]) for key in ("u", "design", "method", "eval_id", "status", "generation")})
    slot.update(u=point, design=denormalize([point], config["design"]["bounds"])[0].tolist(),
                method="maximin", generation=slot["generation"] + 1, eval_id=None, status="planned")
    plan["excluded"].append(point)
    plan["rng_state"] = deepcopy(rng.bit_generator.state)
    plan["strict_lhs"][slot["split"]] = False


def initial_mpt_plan(config, *, excluded=None):
    from .design import canonicalize_design, canonical_units
    settings, bounds = config["sampling"], config["design"]["bounds"]
    rng = np.random.default_rng(config["doe"]["seed"])
    occupied = [canonicalize_design(p, config).u for p in settings["reference_designs"]]
    occupied = list(dict.fromkeys(occupied))
    for point in ([] if excluded is None else excluded):
        if nearest_distances([point], occupied)[0] > 1e-14:
            occupied.append(tuple(point))
    slots = []
    baseline = canonicalize_design(config["design"]["baseline"], config).design_id
    for index, point in enumerate(settings["reference_designs"]):
        record = canonicalize_design(point, config)
        if record.design_id != baseline:
            slots.append({"slot_id": f"reference_{index}", "split": "train", "u": list(record.u),
                          "design": list(record.x), "method": "reference", "generation": 0,
                          "eval_id": None, "status": "planned", "history": []})
    strict = {"train": True, "holdout": True}
    for split, count, seed in (("holdout", settings["test_requests"], config["doe"]["holdout_seed"]),
                               ("train", settings["initial_lhs_points"], config["doe"]["seed"])):
        for i, point in enumerate(canonical_units(lhs(count, seed, 3), config)):
            method = "lhs"
            if nearest_distances([point], occupied)[0] < config["doe"]["min_normalized_distance"]:
                # Fixed test requests must never be silently resampled.
                if split == "holdout":
                    raise ValueError("fixed test request conflicts with reserved reference/coordinate")
                point = np.asarray(maximin(occupied, rng, config["doe"]["min_normalized_distance"], dimension=3))
                method, strict[split] = "maximin", False
            occupied.append(tuple(point))
            slots.append({"slot_id": f"{split}_{i+1:02d}", "split": split, "u": point.tolist(),
                          "design": denormalize([point], bounds)[0].tolist(), "method": method,
                          "generation": 0, "eval_id": None, "status": "planned", "history": []})
    return {"slots": slots, "excluded": [list(p) for p in occupied], "rng_state": deepcopy(rng.bit_generator.state),
            "strict_lhs": strict, "seeds": {"train": config["doe"]["seed"], "holdout": config["doe"]["holdout_seed"]},
            "holdout_labels_sealed": True}
