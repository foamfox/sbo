"""P4: full three-dimensional loop, frozen holdout and independent verification."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

from test_evaluator import lab, solver
from test_design_mpt import mpt_config
from test_mpt_pipeline import make_mpt_run
from sbo.acquisition import candidate_pool, propose
from sbo.config import file_sha256, write_json
from sbo.design import canonicalize_design
from sbo.doe import run_doe
from sbo.evaluator import Evaluator
from sbo.fitting import run_fit
from sbo.optimizer import run_optimize
from sbo.reporting import run_report
from sbo.sampling import denormalize
from sbo.store import SQLiteEvaluationStore
from sbo.surrogate import prepare_training_data, fit_gp, loo_cv
from sbo.verification import holdout_metrics, run_verify


def test_pool_canonical_faces_and_symmetric_boundary(mpt_config):
    pool = candidate_pool(mpt_config, 1)
    assert pool.shape[1] == 3 and len(pool) == len(np.unique(pool, axis=0))
    assert len(pool) < 4096 + 6*256 + 8 + 65
    zero = pool[pool[:, 0] == 0]
    assert len(zero) >= 65 and np.all(zero[:, 1] == .5)
    for axis in range(3):
        for value in (0., 1.): assert np.any(pool[:, axis] == value)


def test_three_dimensional_original_scale_and_loo(mpt_config):
    data = mpt_config.to_dict()
    data["surrogate"]["settings"]["n_restarts_optimizer"] = 0
    from sbo.config import FrozenConfig
    config = FrozenConfig(data)
    unit = np.array([[.1,.2,.1],[.3,.8,.2],[.7,.4,.6],[.9,.7,.9]])
    physical = denormalize(unit, config["design"]["bounds"])
    rows=[]
    for i, p in enumerate(physical):
        record = canonicalize_design(p, config)
        rows.append({"design_id": record.design_id, "eval_id": f"algorithm_only_{i}",
            **dict(zip(("m","p","t"), record.x)), **dict(zip(("u_m","u_p","u_t"), record.u)),
            "split":"train", "status":"success", "purpose":"doe", "config_hash":config.config_hash,
            "panel_count":160, "cd": .006 + .001*unit[i,2]**2, "cl":.5})
    training=prepare_training_data(rows, config)
    model=fit_gp(training, config)
    assert model.x_train.shape == (4,3) and len(model.fit_record["length_scales"]) == 3
    loo=loo_cv(training, config, .006)
    assert len(loo["folds"]) == 4 and all(len(f["training_ids"]) == 3 for f in loo["folds"])
    pilot=deepcopy(rows)
    for row in pilot: row["purpose"]="screening"
    assert prepare_training_data(pilot,config).records[0]["purpose"] == "screening"
    trial_values=config.to_dict(); trial_values["protocol"]["mode"]="functional_trial"
    trial=FrozenConfig(trial_values)
    for row in pilot: row["config_hash"]=trial.config_hash
    with pytest.raises(ValueError): prepare_training_data(pilot,trial)
    leaked=deepcopy(rows); leaked[0]["split"]="holdout"
    with pytest.raises(ValueError): prepare_training_data(leaked, config)


def test_zero_and_insufficient_fixed_test_evidence(mpt_config):
    zero=holdout_metrics([],[],[],mpt_config,.006)
    assert zero["mae"] is None and zero["request_count"] == 32 and not zero["quality_passed"]
    few=holdout_metrics([.006],[.006],[0.],mpt_config,.006)
    assert few["evidence_status"] == "insufficient_test_evidence" and few["success_fraction"] == 1/32


@pytest.mark.parametrize("mode", ["standard", "failure_recovery", "limited_test_evidence", "no_success", "failed_verification"])
def test_full_mpt_loop_freeze_and_report(lab, mpt_config, solver, monkeypatch, mode):
    directory, config = make_mpt_run(lab, mpt_config,
        protocol={"mode":"functional_trial"},
        doe={"initial_points":2,"holdout_points":3},
        sampling={"initial_lhs_points":2,"test_requests":3,"minimum_test_evidence":3 if mode == "limited_test_evidence" else 2},
        budget={"max_successful_sequential_points":1, **({"max_sequential_launches":1} if mode == "no_success" else {})},
        acquisition={"sobol_pool_size":16,"face_points":8,"de":{"maxiter":4,"popsize":5,"tol":1e-6,"atol":1e-12,"polish":False,"workers":1,"updating":"immediate"},
                     **({"failure_recovery":{"method":"ei_backtrack_to_training","fraction":.5,"max_steps":3}} if mode == "failure_recovery" else {})})
    import sbo.evaluator as module
    original=module.run_xfoil
    def panels(geometry, settings, path, **kwargs):
        result=original(geometry, settings, path, **kwargs)
        if settings.panel_count != 160:
            result.stdout_path.write_text(result.stdout_path.read_text().replace("160",str(settings.panel_count)))
            if result.cp_path and result.cp_path.is_file():
                values=np.loadtxt(result.cp_path,skiprows=3)
                sampled=np.column_stack([np.interp(np.linspace(0,1,settings.panel_count),np.linspace(0,1,len(values)),values[:,i]) for i in range(3)])
                np.savetxt(result.cp_path,sampled,header="x y Cp",comments="# ")
        write_json(result.process_path,result.to_dict())
        return result
    monkeypatch.setattr(module,"run_xfoil",panels)
    with Evaluator(directory) as e:
        baseline=e.evaluate(save_cp=True)
        manifest=json.loads((directory/"manifest.json").read_text())
        manifest.update(preflight_passed=True,baseline_eval_id=baseline.eval_id)
        write_json(directory/"manifest.json",manifest)
        e.store.save_stage("baseline","success",{"evaluations":{"160":baseline.eval_id},"artifacts":{}})
    solver[1].extend(["success"] * 5 + ["failed", "failed"])
    assert run_doe(directory)["training_points"] == 6
    sealed=file_sha256(directory/"holdout.csv")
    # All algorithm stages must use coordinate-only access to holdout.
    old=SQLiteEvaluationStore._dataset
    def guarded(self,split,**kwargs):
        if split=="holdout":
            state=self.stage("verify")
            assert state and state["freeze_hash"]
            assert self.connection.execute("SELECT COUNT(*) FROM events WHERE kind='holdout_unsealed'").fetchone()[0] == 1
        return old(self,split,**kwargs)
    monkeypatch.setattr(SQLiteEvaluationStore,"_dataset",guarded)
    assert len(run_fit(directory)["proposal"]["design"]) == 3
    if mode == "no_success":
        solver[1].extend(["failed", "failed"])
        optimization = run_optimize(directory)
        assert not optimization["loop_updated"]
        with pytest.raises(RuntimeError, match="M4 must finish"):
            run_verify(directory)
        report = run_report(directory)
        assert report["p4_acceptance"]["status"] == "incomplete"
        assert not report["test_labels_unsealed"] and report["recommendation"] is None
        return
    if mode == "failure_recovery":
        from sbo.stages import StageIncomplete
        solver[1].extend(["failed", "failed"])
        with pytest.raises(StageIncomplete, match="recovery diagnostic"):
            run_optimize(directory, stop_after_evaluations=1)
        with Evaluator(directory) as e:
            assert e.store.budget_snapshot()["sequential_launches"] == 2
            assert len(e.store.stage("optimize")["history"]) == 1
        optimization=run_optimize(directory, resume=True)
        assert optimization["history"][1]["failure_recovery"]["step"] == 1
        assert optimization["budget"]["sequential_launches"] == 3
    else:
        optimization=run_optimize(directory)
    assert optimization["loop_updated"] and optimization["current_model_id"] == "iter_001"
    assert optimization["history"][0]["t"] > 0
    assert file_sha256(directory/"holdout.csv") == sealed
    if mode == "failed_verification":
        solver[1].extend(["failed"] * 24)
    verification=run_verify(directory)
    quality_failure = mode in {"limited_test_evidence", "failed_verification"}
    assert verification["status"] == ("failed" if quality_failure else "success")
    assert len(verification["shapes"]) == 3
    assert verification["holdout"]["metrics"]["request_count"] == 3
    assert verification["holdout"]["metrics"]["count"] == 2
    assert verification["holdout"]["metrics"]["success_fraction"] == pytest.approx(2/3)
    report=run_report(directory)
    assert report["m5_passed"] == (not quality_failure)
    assert report["p4_acceptance"]["status"] == "passed"
    assert report["p4_acceptance"]["numerical_quality_passed"] == report["m5_passed"]
    if mode == "failed_verification":
        assert report["recommendation"] is None
        assert not (directory/"best_airfoil.dat").exists()
    else:
        assert report["recommendation"]["t"] == .12
        assert "t" in report["recommendation"]["boundary_hits"]
    assert report["optimization"]["successful_sequential_points"] == 1
    assert report["test_coverage"] == {"requests":3,"accepted":2,"failed":1}
    assert report["test_labels_unsealed"]
    with Evaluator(directory) as e:
        assert len(e.store.training_data()) == 7
        before=e.store.budget_snapshot()
    run_verify(directory,resume=True)
    with Evaluator(directory) as e: assert before == e.store.budget_snapshot()
