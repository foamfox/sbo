"""Fixed wide-domain pilot requests, retained failures and resumable evidence."""
from copy import deepcopy
import itertools
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .config import file_sha256, write_json
from .design import canonicalize_design, is_mpt
from .evaluator import Evaluator
from .fitting import _write_csv
from .geometry import GeometryError, generate_from_config
from .sampling import denormalize, lhs
from .stages import StageIncomplete, checkpoint_failure, prerequisites, receipt, run_ownership, update_manifest, verify_receipt


def screening_plan(config):
    if not is_mpt(config):
        raise ValueError("screening requires v2")
    screen = config["screening"]
    physical = denormalize(lhs(screen["lhs_points"], screen["seed"], 3), config["design"]["bounds"])
    diagnostics = [[0., .5, .01], [0., .5, .99]]
    diagnostics += [[m, p, t] for m, p, t in itertools.product((.09, .045), (.1, .9), (.01, .99))]
    diagnostics += [[0., .5, .5], [.09, .5, .5]]
    slots, seen = [], set()
    for role, points in (("lhs", physical), ("reference", config["sampling"]["reference_designs"]), ("diagnostic", diagnostics)):
        for i, point in enumerate(points):
            record = canonicalize_design(point, config)
            if record.design_id in seen:
                continue
            seen.add(record.design_id)
            slots.append({"slot_id": f"{role}_{i+1:02d}", "role": role, "split": "screening",
                "requested_design": list(record.requested_design), "design": list(record.x), "u": list(record.u),
                "design_id": record.design_id, "eval_id": "eval_" + uuid4().hex, "status": "planned"})
    return {"slots": slots, "seed": screen["seed"], "uniform_request_count": screen["lhs_points"],
            "plan_hash": _plan_hash(slots), "complete": False}


def _plan_hash(slots):
    from .surrogate import digest
    return digest([{k: s[k] for k in ("slot_id", "role", "design", "u", "design_id")} for s in slots])


def request_rows(evaluator, slots):
    rows = []
    for slot in slots:
        result = evaluator.store.get_result(slot["eval_id"]) if slot.get("eval_id") else None
        design = slot["design"]
        review_required = bool(result and any(a["status"] == "needs_review" for a in result.attempts))
        row = {"slot_id": slot["slot_id"], "role": slot.get("role", slot.get("method")), "split": slot["split"],
            "m": design[0], "p": design[1], "t": design[2], "generation": slot.get("generation", 0), "eval_id": result.eval_id if result else slot.get("eval_id"),
            "status": result.status if result else slot["status"], "failure_reason": result.failure_reason if result else None,
            "launches": sum(bool(a["runner"].get("launched")) for a in result.attempts) if result and not slot.get("cache_reused", False) else 0,
            "cache_reused": slot.get("cache_reused", False),
            "review_required": review_required,
            "review_decision": ("reject" if result.failure_reason == "manual_review_rejected" else "accept" if result.status == "success" else None) if review_required else None,
            "timeout_count": sum(a["runner"].get("status") == "timeout" for a in result.attempts) if result else 0,
            "cd": (result.aerodynamics or {}).get("cd") if result else None,
            "alpha_deg": (result.aerodynamics or {}).get("alpha_deg") if result else None,
            "cm": (result.aerodynamics or {}).get("cm") if result else None,
            "area": None, "trailing_edge_gap": None, "x_min": None, "x_max": None, "y_min": None, "y_max": None}
        try:
            if "geometry_diagnostics" in slot:
                row.update(slot["geometry_diagnostics"])
                rows.append(row)
                continue
            geometry = generate_from_config(evaluator.config, design)
            row.update(area=geometry.checks.signed_area, trailing_edge_gap=geometry.checks.trailing_edge_gap,
                x_min=float(geometry.coordinates[:, 0].min()), x_max=float(geometry.coordinates[:, 0].max()),
                y_min=float(geometry.coordinates[:, 1].min()), y_max=float(geometry.coordinates[:, 1].max()))
        except GeometryError:
            pass
        slot["geometry_diagnostics"] = {k: row[k] for k in ("area", "trailing_edge_gap", "x_min", "x_max", "y_min", "y_max")}
        rows.append(row)
    return rows


def coverage(rows):
    layers = []
    for low, high in ((.01, .1), (.1, .2), (.2, .4), (.4, .99)):
        group = [r for r in rows if low <= r["t"] and (r["t"] < high or high == .99 and r["t"] == high)]
        layers.append({"t_lower": low, "t_upper": high, "upper_inclusive": high == .99,
            "requests": len(group), "geometry_invalid": sum(r["status"] == "geometry_invalid" for r in group),
            "process_launches": sum(r["launches"] for r in group), "valid": sum(r["status"] == "success" for r in group),
            "solver_failed": sum(r["status"] == "failed" and not r.get("review_required", False) for r in group),
            "review_rejected": sum(r.get("review_decision") == "reject" for r in group),
            "needs_review": sum(r.get("review_required", r["status"] == "needs_review") for r in group),
            "pending_reviews": sum(r["status"] == "needs_review" for r in group),
            "timeouts": sum(r["timeout_count"] for r in group)})
    uniform = [r for r in rows if r["role"] == "lhs"]
    tests = [r for r in rows if r["split"] == "holdout"]
    return {"requests": len(rows), "valid": sum(r["status"] == "success" for r in rows), "layers": layers,
        "uniform_lhs_requests": len(uniform), "uniform_lhs_valid": sum(r["status"] == "success" for r in uniform),
        "uniform_lhs_success_fraction": sum(r["status"] == "success" for r in uniform) / len(uniform) if uniform else None,
        "test_requests": len(tests), "test_valid": sum(r["status"] == "success" for r in tests),
        "test_success_fraction": sum(r["status"] == "success" for r in tests) / len(tests) if tests else None,
        "stratum_means_are_not_global_estimate": True}


def export_requests(evaluator, slots):
    requests = []
    for slot in deepcopy(slots):
        for previous in slot.get("history", []):
            requests.append({**previous, "slot_id": slot["slot_id"], "split": slot["split"],
                             "role": previous.get("method", slot.get("role")), "history": []})
        requests.append(slot)
    rows = request_rows(evaluator, requests)
    _write_csv(evaluator.run_dir / "design-requests.csv", rows, list(rows[0]))
    report = coverage(rows)
    write_json(evaluator.run_dir / "coverage.json", report)
    directory = evaluator.run_dir / "datasets"
    directory.mkdir(exist_ok=True)
    from .surrogate import digest
    write_json(directory / "manifest.json", {"schema_version": "2.0", "config_hash": evaluator.config.config_hash,
        "problem_id": evaluator.config["problem"]["id"], "dataset_hash": digest(rows), "coverage": report,
        "request_file_sha256": file_sha256(evaluator.run_dir / "design-requests.csv"), "holdout_labels_sealed": True})
    return report


def _report(evaluator, state, status, reason=None):
    rows = request_rows(evaluator, state["slots"])
    report = {"status": status, "complete": state["complete"], "stop_reason": reason,
        "config_hash": evaluator.config.config_hash, "problem_id": evaluator.config["problem"]["id"],
        "plan_hash": state["plan_hash"], "seed": state["seed"], "screening_launch_limit": evaluator.config["screening"]["max_process_launches"],
        "coverage": export_requests(evaluator, state["slots"]),
        "budget": evaluator.store.budget_snapshot(), "requests": rows,
        "calibration_status": "pending", "unresolved_gates": ["training sample learning curve", "wide-domain LOO threshold applicability", "manual-review thresholds"],
        "scope": "Pilot solver coverage only; no global feasibility or optimality certification. Pilot labels are excluded from formal tests."}
    write_json(evaluator.run_dir / "domain-screening.json", report)
    _write_csv(evaluator.run_dir / "domain-screening.csv", rows, list(rows[0]))
    lines = ["# NACA4 m/p/t domain screening", "", f"Status: {status}; complete: {state['complete']}; stop: {reason}",
        f"Requests: {len(rows)}; accepted: {report['coverage']['valid']}; launches: {report['budget']['process_launches']}.",
        f"Uniform LHS success fraction: {report['coverage']['uniform_lhs_success_fraction']}; denominator: {report['coverage']['uniform_lhs_requests']}.",
        "", "Calibration remains pending. Diagnostic/reference requests are excluded from the uniform-domain estimate.",
        "", "| t interval | requests | geometry failures | launches | valid | review | timeouts |", "|---|---:|---:|---:|---:|---:|---:|"]
    for layer in report["coverage"]["layers"]:
        lines.append(f"| {layer['t_lower']}..{layer['t_upper']} | {layer['requests']} | {layer['geometry_invalid']} | {layer['process_launches']} | {layer['valid']} | {layer['needs_review']} | {layer['timeouts']} |")
    (evaluator.run_dir / "domain-screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_screening(run_dir, *, resume=False, stop_after=None):
    if stop_after is not None and (type(stop_after) is not int or stop_after <= 0):
        raise ValueError("stop_after must be positive")
    with Evaluator(run_dir) as evaluator, run_ownership(evaluator.store):
        prerequisites(evaluator, "doe")
        if evaluator.config["protocol"]["mode"] != "screening":
            raise ValueError("screening requires an independent screening-mode run")
        state = evaluator.store.stage("screening")
        if state and state["status"] == "success":
            verify_receipt(evaluator.run_dir, state)
            return json.loads((evaluator.run_dir / "domain-screening.json").read_text())
        if state and not resume:
            raise StageIncomplete("screening already started; use --resume")
        state = state or screening_plan(evaluator.config)
        if _plan_hash(state["slots"]) != state["plan_hash"]:
            raise RuntimeError("screening plan identity changed")
        completed = 0
        try:
            evaluator.store.save_stage("screening", "running", state)
            for slot in state["slots"]:
                if slot["status"] in {"success", "failed", "geometry_invalid"}:
                    if slot["status"] == "success":
                        old = evaluator.store.get_result(slot["eval_id"])
                        if not evaluator._cache_valid(old, False):
                            raise RuntimeError("completed pilot source evidence changed")
                    continue
                evaluator.store.save_stage("screening", "running", state)
                result = evaluator.evaluate(slot["requested_design"], purpose="screening", evaluation_id=slot["eval_id"], resume=resume)
                slot["cache_reused"] = result.eval_id != slot["eval_id"]
                slot.update(status=result.status, eval_id=result.eval_id)
                evaluator.store.save_stage("screening", "running", state)
                _report(evaluator, state, "running")
                if result.status == "needs_review":
                    raise StageIncomplete("explicit review required for " + result.eval_id, "needs_review")
                if result.status == "skipped" or (result.failure_reason or "").startswith("retry_budget_exhausted"):
                    raise StageIncomplete("screening budget exhausted", "budget_stopped")
                systemic = {"launch_failed", "cleanup_failed", "solver_identity_mismatch", "solver_setting_mismatch", "aborted"}
                if any(a["runner"].get("status") in systemic for a in result.attempts):
                    raise StageIncomplete("screening environment failure", "failed")
                completed += 1
                if stop_after is not None and completed >= stop_after:
                    raise StageIncomplete("requested screening recovery boundary")
            state["complete"] = True
            report = _report(evaluator, state, "success")
            state["artifacts"] = receipt(evaluator.run_dir, ["domain-screening.json", "domain-screening.csv", "domain-screening.md"])
            evaluator.store.save_stage("screening", "success", state)
            update_manifest(evaluator, "screening", "success", screening_passed=True)
            return report
        except BaseException as exc:
            _report(evaluator, state, getattr(exc, "status", "interrupted"), str(exc))
            checkpoint_failure(evaluator, "screening", state, exc, export_datasets=False)
            raise
