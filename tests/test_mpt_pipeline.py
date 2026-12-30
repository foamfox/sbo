"""P2/P3/P4 tests use archived solver output only in disposable test runs."""
import json
from pathlib import Path
import numpy as np
import pytest

from test_evaluator import lab, solver
from test_design_mpt import mpt_config
from sbo.config import FrozenConfig, create_run, write_json
from sbo.design import canonicalize_design
from sbo.doe import run_doe
from sbo.evaluator import Evaluator
from sbo.screening import screening_plan, run_screening
from sbo.stages import StageIncomplete


def make_mpt_run(lab, mpt_config, name="mpt", **changes):
    data = mpt_config.to_dict()
    data["runtime"]["runs_root"] = str(lab)
    data["surrogate"]["settings"]["n_restarts_optimizer"] = 0
    for key, value in changes.items(): data[key].update(value)
    config = FrozenConfig(data)
    return create_run(config, name), config


def ready_mpt_run(lab, mpt_config):
    directory, config = make_mpt_run(lab, mpt_config)
    with Evaluator(directory) as e:
        baseline = e.evaluate(save_cp=True)
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest.update(preflight_passed=True, baseline_eval_id=baseline.eval_id)
        write_json(directory / "manifest.json", manifest)
        e.store.save_stage("baseline", "success", {"evaluations": {"160": baseline.eval_id}, "artifacts": {}})
    return directory, config


def test_symmetric_cache_and_request_audit(lab, mpt_config, solver):
    directory, config = make_mpt_run(lab, mpt_config)
    with Evaluator(directory) as e:
        a = e.evaluate([0., .1, .12], purpose="doe")
        b = e.evaluate([0., .9, .12], purpose="doe")
        assert a.eval_id == b.eval_id and b.cache_hit
        assert a.problem_id == config["problem"]["id"] and a.physical_context_hash
        assert len(e.store.training_data()) == 1
        assert len(e.store.exclusion_coordinates()[0]) == 7
        assert e.store.budget_snapshot()["process_launches"] == 1
        events = [json.loads(r[0]) for r in e.store.connection.execute("SELECT payload_json FROM events WHERE kind='design_requested'")]
        assert [r["requested_design"][1] for r in events] == [.1, .9]
        e.store.export_csv()
        assert "u_t" in (directory / "samples.csv").read_text()


def test_crash_after_commit_resumes_same_mpt_without_launch(lab, mpt_config, solver):
    directory, _ = make_mpt_run(lab, mpt_config)
    with Evaluator(directory) as e:
        a = e.evaluate([.04,.4,.15], purpose="doe", evaluation_id="eval_mpt_crash")
        before = e.store.budget_snapshot()
    with Evaluator(directory) as e:
        b = e.evaluate([.04,.4,.15], purpose="doe", evaluation_id="eval_mpt_crash", resume=True)
        assert b.design_id == a.design_id and e.store.budget_snapshot() == before
    assert len(solver[0]) == 1


def test_crash_between_attempt_and_evaluation_commit(lab, mpt_config, solver, monkeypatch):
    directory, config = make_mpt_run(lab, mpt_config)
    with Evaluator(directory) as e:
        def crash(result):
            raise KeyboardInterrupt("injected crash after durable attempt")
        monkeypatch.setattr(e.store, "finish_evaluation", crash)
        with pytest.raises(KeyboardInterrupt):
            e.evaluate([.0237,.436,.127], purpose="doe", evaluation_id="eval_mpt_attempt_gap")
        assert e.store.budget_snapshot()["process_launches"] == 1
    with Evaluator(directory) as e:
        result=e.resume("eval_mpt_attempt_gap")
        assert result.status == "success"
        assert result.design_id == canonicalize_design([.0237,.436,.127],config).design_id
        assert e.store.budget_snapshot()["process_launches"] == 1
    assert len(solver[0]) == 1


def test_sequential_retry_launch_hard_cap(lab, mpt_config, solver):
    directory, _ = make_mpt_run(lab, mpt_config, budget={"max_sequential_launches": 1})
    solver[1].extend(["failed", "success"])
    with Evaluator(directory) as e:
        result = e.evaluate([.02,.4,.15], purpose="sequential")
        assert result.aerodynamics is None and "sequential_launch_budget" in result.failure_reason
        assert e.store.budget_snapshot()["sequential_launches"] == 1
    assert len(solver[0]) == 1


def test_geometry_failure_is_persisted_without_launch_and_resumes(lab,mpt_config,solver,monkeypatch):
    from sbo.geometry import GeometryError
    directory, config=make_mpt_run(lab,mpt_config)
    def invalid(*args,**kwargs): raise GeometryError("invalid NACA contour: self_intersection")
    monkeypatch.setattr("sbo.evaluator.generate_from_config",invalid)
    with Evaluator(directory) as e:
        result=e.evaluate([.09,.1,.99],purpose="doe",evaluation_id="eval_invalid_geometry")
        assert result.status == "geometry_invalid" and result.aerodynamics is None
        assert e.resume(result.eval_id) == result
        assert e.store.budget_snapshot()["process_launches"] == 0
        with pytest.raises(ValueError): e.evaluate([.09,.1,.99],evaluation_id="../escape")
    assert not solver[0]


def test_fixed_test_failure_retained_across_resume(lab, mpt_config, solver):
    directory, config = ready_mpt_run(lab, mpt_config)
    # Three reference slots + 32 LHS training slots precede fixed test requests.
    solver[1].extend(["failed", "failed"] + ["success"] * 35 + ["failed", "failed"])
    with pytest.raises(StageIncomplete): run_doe(directory, stop_after=37)
    with Evaluator(directory) as e:
        state = e.store.stage("doe")
        slots = [s for s in state["slots"] if s["split"] == "holdout"]
        first = slots[0].copy()
        assert first["status"] == "failed" and first["generation"] == 0 and not first["history"]
    report = run_doe(directory, resume=True)
    assert report["training_points"] == 36 and report["sealed_holdout_points"] == 31
    with Evaluator(directory) as e:
        state = e.store.stage("doe")
        slot = next(s for s in state["slots"] if s["slot_id"] == first["slot_id"])
        assert slot == first
        assert all(r["split"] == "train" for r in e.store.training_data())
        with pytest.raises(ValueError): e.store.final_holdout_data("unfrozen")
    assert report["coverage"]["test_requests"] == 32 and report["coverage"]["test_valid"] == 31
    assert report["coverage"]["requests"] == 69  # Baseline + 35 current training + one failed training + 32 fixed tests.
    import csv
    rows=list(csv.DictReader((directory/"design-requests.csv").open(encoding="utf-8")))
    assert sum(r["split"] == "train" and r["status"] == "failed" for r in rows) == 1


def test_screening_fixed_plan_and_resume(lab, mpt_config, solver):
    directory, config = ready_mpt_run(lab, mpt_config)
    plan = screening_plan(config)
    assert len(plan["slots"]) == 80 and sum(s["role"] == "lhs" for s in plan["slots"]) == 64
    solver[1].extend(["failed"] * 8)
    with pytest.raises(StageIncomplete): run_screening(directory, stop_after=4)
    with Evaluator(directory) as e:
        before = e.store.stage("screening")
        assert all(s["status"] == "failed" for s in before["slots"][:4])
    report = run_screening(directory, resume=True)
    assert report["complete"] and report["coverage"]["requests"] == 80
    assert report["coverage"]["uniform_lhs_requests"] == 64
    with Evaluator(directory) as e:
        assert e.store.stage("screening")["slots"][:4] == before["slots"][:4]
        assert e.store.budget_snapshot()["process_launches"] <= 200


def test_review_pauses_pilot_without_replacing_request(lab, mpt_config, solver):
    directory, _ = ready_mpt_run(lab, mpt_config)
    solver[1].append("review")
    with pytest.raises(StageIncomplete, match="review"): run_screening(directory)
    report = json.loads((directory / "domain-screening.json").read_text())
    assert report["status"] == "needs_review" and not report["complete"]
    assert report["requests"][0]["status"] == "needs_review"

    with Evaluator(directory) as e:
        state=e.store.stage("screening")
        e.review(state["slots"][0]["eval_id"],"reject","explicit test review decision")
        from sbo.screening import export_requests
        diagnostic=export_requests(e,state["slots"])
        assert sum(layer["needs_review"] for layer in diagnostic["layers"]) == 1
        assert sum(layer["pending_reviews"] for layer in diagnostic["layers"]) == 0
        assert sum(layer["solver_failed"] for layer in diagnostic["layers"]) == 0
        assert sum(layer["review_rejected"] for layer in diagnostic["layers"]) == 1


def test_training_request_cap_does_not_generate_extra_proposal(lab,mpt_config,solver):
    directory, config=make_mpt_run(lab,mpt_config,sampling={"max_training_requests":36})
    with Evaluator(directory) as e:
        baseline=e.evaluate(save_cp=True)
        manifest=json.loads((directory/"manifest.json").read_text())
        manifest.update(preflight_passed=True,baseline_eval_id=baseline.eval_id)
        write_json(directory/"manifest.json",manifest)
        e.store.save_stage("baseline","success",{"evaluations":{"160":baseline.eval_id},"artifacts":{}})
    solver[1].extend(["failed","failed"])
    with pytest.raises(StageIncomplete,match="initial_dataset_incomplete"):
        run_doe(directory)
    with Evaluator(directory) as e:
        state=e.store.stage("doe")
        assert state["status"] == "initial_dataset_incomplete"
        assert 1+sum(1+len(s["history"]) for s in state["slots"] if s["split"]=="train") == 36
        assert state["slots"][0]["status"] == "failed" and not state["slots"][0]["history"]
