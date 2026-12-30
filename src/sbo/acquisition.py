"""Minimization EI on original CD, Sobol/boundary pool and serial DE comparison.

This module cannot launch XFOIL. Proposals are unassessed coordinates, not labels.
Exclusions contain coordinates only; sealed holdout outcomes never enter a score.
"""
from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from .design import canonical_units, is_mpt
from .geometry import GeometryError, generate_from_config
from .sampling import denormalize, nearest_distances, sobol
from .surrogate import digest

ACQUISITION_VERSION = "ei-sobol-de-v2"
# Explicit finite search settings, recorded in every proposal (not aerodynamic fidelity).
DE_OPTIONS = {"maxiter": 128, "popsize": 15, "tol": 1e-6, "atol": 1e-12,
              "polish": True, "workers": 1, "updating": "immediate"}


class CandidateExhausted(RuntimeError):
    status = "failed"


def expected_improvement(mean, std, f_best: float, xi: float, *, sigma_zero_threshold: float = 1e-12) -> np.ndarray:
    """EI for minimizing CD; at tiny sigma use positive part of f_best - mu - xi."""
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(std, dtype=float))
    if (not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0)
            or not np.isfinite([f_best, xi, sigma_zero_threshold]).all() or xi < 0 or sigma_zero_threshold <= 0):
        raise ValueError("EI requires finite predictions, nonnegative std/xi and positive sigma threshold")
    improvement = f_best - mean - xi
    active = std > sigma_zero_threshold
    z = np.zeros_like(improvement)
    np.divide(improvement, std, out=z, where=active)
    with np.errstate(over="ignore", under="ignore"):
        smooth = improvement * ndtr(z) + std * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)
    result = np.maximum(np.where(active, smooth, improvement), 0)
    if not np.isfinite(result).all():
        raise ValueError("EI overflow/nonfinite value")
    return result


def validate_acquisition_settings(config):
    a = config["acquisition"]
    fixed = {"method": "expected_improvement", "optimizer": "differential_evolution",
             "sobol_seed_policy": "iteration_seed", "compare_optimizer_with_pool": True,
             "exploration_method": "maximin_distance_to_training", "sigma_zero_policy": "positive_part_of_improvement"}
    if any(a[name] != value for name, value in fixed.items()):
        raise ValueError("unsupported acquisition policy")
    if set(a["exclude"]) != {"successful", "failed", "reserved_holdout", "running"}:
        raise ValueError("acquisition must exclude all occupied coordinate categories")
    if set(a["fallback_on"]) != {"invalid_ei", "degenerate_ei", "duplicate_proposal"}:
        raise ValueError("unsupported acquisition fallback policy")
    if (a["xi"] < 0 or a["sigma_zero_threshold"] <= 0 or a["min_normalized_distance"] <= 0
            or a["exploration_every_successful_points"] <= 0 or a["boundary_points_per_edge"] < 2
            or a["seed_base"] < 0 or a["iteration_start"] < 1):
        raise ValueError("invalid acquisition numerical settings")
    if is_mpt(config):
        recovery = a.get("failure_recovery")
        if recovery is not None and (recovery["method"] != "ei_backtrack_to_training"
                or not 0 < recovery["fraction"] < 1 or recovery["max_steps"] <= 0):
            raise ValueError("invalid bounded failure recovery policy")
        de = a["de"]
        if (de["workers"] != 1 or de["updating"] != "immediate" or de["maxiter"] <= 0 or de["popsize"] <= 0
                or de["tol"] < 0 or de["atol"] < 0 or a["face_points"] <= 0 or a["face_points"] & (a["face_points"]-1)):
            raise ValueError("invalid v2 DE/face settings")
    count = a["sobol_pool_size"]
    if count <= 0 or count & (count - 1):
        raise ValueError("Sobol pool size must be a positive power of two")


def candidate_pool(config, iteration: int) -> np.ndarray:
    validate_acquisition_settings(config)
    a = config["acquisition"]
    if type(iteration) is not int or iteration < a["iteration_start"]:
        raise ValueError("invalid acquisition iteration")
    if is_mpt(config):
        import itertools
        seed = a["seed_base"] + iteration
        arrays = [sobol(a["sobol_pool_size"], seed, scramble=a["sobol_scramble"], dimension=3)]
        if a["supplement_boundaries"]:
            for axis in range(3):
                for side in (0., 1.):
                    face = np.empty((a["face_points"], 3))
                    face[:, axis] = side
                    face[:, [j for j in range(3) if j != axis]] = sobol(a["face_points"], seed + 1 + 2*axis + int(side), dimension=2)
                    arrays.append(face)
            arrays.append(np.c_[np.zeros(a["boundary_points_per_edge"]), np.full(a["boundary_points_per_edge"], .5), np.linspace(0, 1, a["boundary_points_per_edge"])])
        if a["include_corners"]:
            arrays.append(np.array(list(itertools.product((0., 1.), repeat=3))))
        return np.unique(canonical_units(np.vstack(arrays), config), axis=0)
    arrays = [sobol(a["sobol_pool_size"], a["seed_base"] + iteration, scramble=a["sobol_scramble"])]
    nodes = np.linspace(0, 1, a["boundary_points_per_edge"])
    if not a["include_corners"]:
        nodes = nodes[1:-1]
    if a["supplement_boundaries"] and len(nodes):
        arrays.extend([np.c_[nodes, np.zeros_like(nodes)], np.c_[nodes, np.ones_like(nodes)],
                       np.c_[np.zeros_like(nodes), nodes], np.c_[np.ones_like(nodes), nodes]])
    if a["include_corners"]:
        arrays.append(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
    return np.unique(np.vstack(arrays), axis=0)


def _coordinates(points, dimension=2) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.empty((0, dimension))
    if array.ndim != 2 or array.shape[1] != dimension or not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
        raise ValueError("exclusion/training coordinates must lie inside the unit square")
    return array


def propose(model, config, excluded, *, f_best: float, iteration: int = 1,
            successful_sequential_points: int = 0, poor_loo: bool = False,
            recovery_from=None, recovery_step: int = 0) -> dict[str, Any]:
    validate_acquisition_settings(config)
    if type(successful_sequential_points) is not int or successful_sequential_points < 0:
        raise ValueError("successful sequential count must be a nonnegative integer")
    if not np.isfinite(f_best):
        raise ValueError("f_best must be finite and in original CD units")
    a = config["acquisition"]
    dimension = len(config["design"]["variables"])
    recovery_policy = a.get("failure_recovery") if is_mpt(config) else None
    if recovery_from is not None:
        if (recovery_policy is None or type(recovery_step) is not int
                or not 1 <= recovery_step <= recovery_policy["max_steps"]):
            raise ValueError("failure recovery requires a configured, bounded step")
        recovery_origin = _coordinates([recovery_from], dimension)[0]
    elif recovery_step != 0:
        raise ValueError("failure recovery step requires a failed origin")
    training = _coordinates(model.x_train, dimension)
    if not len(training):
        raise ValueError("acquisition requires training coordinates")
    occupied = _coordinates(excluded, dimension)
    if is_mpt(config):
        occupied = canonical_units(occupied, config)
    de_options = dict(a["de"]) if is_mpt(config) else DE_OPTIONS.copy()
    # The DB and vectorized normalization can differ by a final floating-point
    # bit. Add missing training coordinates without counting those twice.
    for point in training:
        if nearest_distances([point], occupied)[0] > 1e-14:
            occupied = np.vstack([occupied, point])
    occupied = np.unique(occupied, axis=0)
    raw_pool = candidate_pool(config, iteration)
    distances = nearest_distances(raw_pool, occupied)
    pool = raw_pool[distances >= a["min_normalized_distance"]]
    if not len(pool):
        raise CandidateExhausted("no pool point satisfies normalized exclusion distance")
    seed = a["seed_base"] + iteration
    prediction_error, pool_ei = None, None
    de_record = {"attempted": False, "seed": seed, "options": de_options.copy(), "warnings": []}
    diagnostics = []
    geometry_rejections = {}
    with threadpool_limits(limits=1):
        try:
            mean, std = model.predict_normalized(pool)
            pool_ei = expected_improvement(mean, std, f_best, a["xi"], sigma_zero_threshold=a["sigma_zero_threshold"])
            if np.asarray(pool_ei).shape != (len(pool),):
                raise ValueError("predictor returned an incorrect pool shape")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            prediction_error = f"{type(exc).__name__}: {exc}"
        max_pool_ei = float(np.max(pool_ei)) if pool_ei is not None else None
        reason = None
        if poor_loo and a["exploration_on_poor_loo"]:
            reason = "poor_loo_exploration"
        elif (successful_sequential_points + 1) % a["exploration_every_successful_points"] == 0:
            reason = "scheduled_exploration"
        elif pool_ei is None:
            reason = "invalid_ei"
        elif max_pool_ei <= 0:
            reason = "degenerate_ei"

        def canonical(point):
            return canonical_units(np.asarray(point)[None, :], config)[0] if is_mpt(config) else np.asarray(point)

        def geometry(point):
            if np.asarray(point).shape != (dimension,) or not np.isfinite(point).all() or np.any(point < 0) or np.any(point > 1):
                return None
            point = canonical(point)
            if nearest_distances([point], occupied)[0] < a["min_normalized_distance"]:
                return None
            try:
                return generate_from_config(config, denormalize([point], config["design"]["bounds"])[0])
            except GeometryError as exc:
                reason = str(exc)
                geometry_rejections[reason] = geometry_rejections.get(reason, 0) + 1
                return None

        winner, winner_geometry, source = None, None, None
        recovery_record = None
        if recovery_from is not None:
            # Backtrack from a committed failed request toward accepted training
            # coordinates. No failed/test labels, classifier, penalty CD, or new
            # domain bound is introduced. Rank only these new points by the same
            # original-scale EI; return to global search after the bounded chain.
            remaining = (1 - recovery_policy["fraction"]) ** recovery_step
            recovery_pool = canonical_units(training + remaining * (recovery_origin - training), config)
            recovery_pool = np.unique(recovery_pool, axis=0)
            recovery_pool = recovery_pool[nearest_distances(recovery_pool, occupied) >= a["min_normalized_distance"]]
            recovery_record = {"method": recovery_policy["method"], "origin_u": recovery_origin.tolist(),
                               "step": recovery_step, "remaining_fraction": remaining,
                               "candidate_count": len(recovery_pool), "candidate_hash": digest(recovery_pool.tolist())}
            if len(recovery_pool):
                try:
                    means, stds = model.predict_normalized(recovery_pool)
                    scores = expected_improvement(means, stds, f_best, a["xi"], sigma_zero_threshold=a["sigma_zero_threshold"])
                    if scores.shape != (len(recovery_pool),):
                        raise ValueError("incorrect recovery prediction shape")
                    for index in np.argsort(-scores, kind="stable"):
                        checked = geometry(recovery_pool[index])
                        if checked is not None:
                            winner, winner_geometry, source = recovery_pool[index], checked, "recovery_pool"
                            reason = "failed_solve_backtracking"
                            break
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    diagnostics.append(f"recovery_prediction_failed:{type(exc).__name__}: {exc}")
            if winner is None:
                diagnostics.append("recovery_exhausted:using_global_search")
        if winner is None and reason is None:
            # Validate geometry of proposed winners, rather than generating thousands
            # of expensive contours during GP-only objective evaluations.
            for index in np.argsort(-pool_ei, kind="stable"):
                checked = geometry(pool[index])
                if checked is not None:
                    winner, winner_geometry, source = pool[index], checked, "pool"
                    break
            if winner is None:
                raise CandidateExhausted("no geometrically valid pool proposal")
            winner_ei = float(pool_ei[index])

            def objective(point):
                point = canonical(point)
                if nearest_distances([point], occupied)[0] < a["min_normalized_distance"]:
                    return np.inf
                try:
                    mu, sigma = model.predict_normalized(np.asarray(point)[None, :])
                    ei = expected_improvement(mu, sigma, f_best, a["xi"], sigma_zero_threshold=a["sigma_zero_threshold"])
                    return -float(ei[0])
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    return np.inf

            de_record["attempted"] = True
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                try:
                    result = differential_evolution(objective, [(0., 1.)] * dimension, seed=seed, **de_options)
                    checked = geometry(result.x)
                    objective_value = objective(result.x)
                    de_record.update(converged=bool(result.success), message=str(result.message),
                                     function_evaluations=int(result.nfev), iterations=int(result.nit),
                                     u=np.asarray(result.x).tolist(), valid=bool(checked is not None and np.isfinite(objective_value)),
                                     ei=float(-objective_value) if np.isfinite(objective_value) else None)
                    if de_record["valid"] and -objective_value > winner_ei:
                        winner, winner_geometry, source = canonical(result.x), checked, "differential_evolution"
                    elif not de_record["valid"]:
                        diagnostics.append("de_candidate_discarded:invalid_geometry_or_exclusion")
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    de_record.update(error=f"{type(exc).__name__}: {exc}", valid=False)
                    diagnostics.append("de_failed:using_valid_pool")
                de_record["warnings"] = [{"category": item.category.__name__, "message": str(item.message)} for item in captured]
            reason = "maximum_expected_improvement"
        elif winner is None:
            train_distances = nearest_distances(pool, training)
            for index in np.argsort(-train_distances, kind="stable"):
                checked = geometry(pool[index])
                if checked is not None:
                    winner, winner_geometry, source = pool[index], checked, "maximin_pool"
                    break
            if winner is None:
                raise CandidateExhausted("no geometrically valid maximin proposal")
        mu_cd, sigma_cd, ei_value = None, None, None
        try:
            mean, std = model.predict_normalized(np.asarray(winner)[None, :])
            value = expected_improvement(mean, std, f_best, a["xi"], sigma_zero_threshold=a["sigma_zero_threshold"])
            mu_cd, sigma_cd, ei_value = float(mean[0]), float(std[0]), float(value[0])
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            prediction_error = f"{type(exc).__name__}: {exc}"
    winner = np.asarray(winner, dtype=float)
    return {"status": "proposed", "assessed": False, "acquisition_version": ACQUISITION_VERSION,
            **({"failure_recovery": recovery_record} if recovery_from is not None else {}),
            "iteration": iteration, "seed": seed, "successful_sequential_points_before": successful_sequential_points,
            "u": np.asarray(winner).tolist(), "design": [getattr(winner_geometry, k) for k in config["design"]["variables"]],
            "m": winner_geometry.m, "p": winner_geometry.p, "t": winner_geometry.t,
            "mu_cd": mu_cd, "sigma_cd": sigma_cd, "ei": ei_value, "f_best_cd": float(f_best), "xi_cd": a["xi"],
            "reason": reason, "source": source, "poor_loo": bool(poor_loo), "boundary_hit": bool(np.any((winner == 0) | (winner == 1))),
            "min_excluded_distance": float(nearest_distances([winner], occupied)[0]),
            "min_training_distance": float(nearest_distances([winner], training)[0]),
            "minimum_distance_threshold": a["min_normalized_distance"], "max_pool_ei": max_pool_ei,
            "pool_total_points": len(raw_pool), "pool_valid_distance_points": len(pool), "pool_hash": digest(raw_pool.tolist()),
            "exclusion_coordinates_hash": digest(occupied.tolist()), "exclusion_count": len(occupied),
            "de": de_record, "prediction_error": prediction_error, "diagnostics": diagnostics,
            "geometry_rejections": geometry_rejections,
            "geometry_hash": winner_geometry.geometry_hash, "geometry_file_sha256": winner_geometry.file_sha256,
            "holdout_labels_used": False, "prediction_scale": "original_cd", "new_solver_launches": 0}
