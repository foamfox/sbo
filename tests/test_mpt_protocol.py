"""Formal trials cannot invent a calibrated pilot or change bound evidence."""
import json
import pytest
from test_evaluator import lab
from test_design_mpt import mpt_config
from test_mpt_pipeline import make_mpt_run
from sbo.config import ConfigurationError, FrozenConfig, create_run, file_sha256, write_json
from sbo.protocol import freeze_protocol, verify_protocol


def decisions():
    return {k: {"reason": "software test only", "evidence": "synthetic protocol fixture; no aerodynamic claim"}
            for k in ("training_sample_count", "review_thresholds", "loo_thresholds", "panel_repeat_thresholds", "failure_guard")}


def test_formal_protocol_requires_completed_pilot(lab, mpt_config):
    directory, config=make_mpt_run(lab,mpt_config)
    write_json(directory/"domain-screening.json", {"status":"needs_review","complete":False})
    with pytest.raises(ConfigurationError,match="incomplete"):
        freeze_protocol(directory,config,decisions())
    assert not (directory/"protocol-calibration.json").exists()
    with pytest.raises(ConfigurationError): freeze_protocol(directory,config,{})


def test_formal_protocol_hash_and_settings_immutable(lab,mpt_config):
    directory, config=make_mpt_run(lab,mpt_config)
    write_json(directory/"domain-screening.json", {"status":"success","complete":True,
        "coverage":{"requests":80,"uniform_lhs_requests":64},"config_hash":config.config_hash,"problem_id":config["problem"]["id"]})
    formal=freeze_protocol(directory,config,decisions())
    trial=create_run(formal,"formal_trial")
    assert json.loads((trial/"manifest.json").read_text())["protocol_hash"] == verify_protocol(formal)
    with pytest.raises(FileExistsError): freeze_protocol(directory,config,decisions())
    changed=formal.to_dict(); changed["quality"]["loo"]["absolute_cd_threshold"] *= 2
    with pytest.raises(ConfigurationError): create_run(FrozenConfig(changed),"changed_threshold")
    assert not (lab/"changed_threshold").exists()
    (directory/"domain-screening.json").write_text("{}")
    with pytest.raises(ConfigurationError,match="hash"): verify_protocol(formal)


def test_protocol_revision_retains_original_pilot_and_run(lab, mpt_config):
    directory, config = make_mpt_run(lab, mpt_config)
    write_json(directory/"domain-screening.json", {"status":"success","complete":True,
        "coverage":{"requests":80,"uniform_lhs_requests":64},"config_hash":config.config_hash,"problem_id":config["problem"]["id"]})
    original = freeze_protocol(directory, config, decisions())
    old_trial = create_run(original, "old_trial")
    original_hash = verify_protocol(original)
    source_hash = file_sha256(directory/"domain-screening.json")
    values = original.to_dict()
    values["acquisition"]["failure_recovery"] = {"method":"ei_backtrack_to_training","fraction":.5,"max_steps":3}
    revision_path = lab/"revision.json"
    revised = freeze_protocol(directory, values, decisions(), calibration_file=revision_path)
    new_trial = create_run(revised, "revised_trial")
    assert verify_protocol(revised) != original_hash
    assert verify_protocol(original) == original_hash
    assert file_sha256(directory/"domain-screening.json") == source_hash
    assert json.loads((old_trial/"manifest.json").read_text())["protocol_hash"] == original_hash
    assert json.loads((new_trial/"manifest.json").read_text())["protocol_hash"] == verify_protocol(revised)
    with pytest.raises(FileExistsError):
        freeze_protocol(directory, values, decisions(), calibration_file=revision_path)
    revision_path.write_text("{}")
    from sbo.config import verify_run_config
    with pytest.raises((ConfigurationError, KeyError)):
        verify_run_config(new_trial, revised)
    verify_run_config(old_trial, original)
