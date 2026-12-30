"""Bind formal v2 trials to completed pilot evidence and explicit calibration."""
import json
from pathlib import Path

from .config import ConfigurationError, FrozenConfig, file_sha256, load_config
from .design import is_mpt


def protocol_settings(config):
    c = config.to_dict() if hasattr(config, "to_dict") else config
    return {k: c[k] for k in ("problem", "design", "geometry", "flow", "xfoil", "sampling", "doe",
                              "surrogate", "acquisition", "budget", "quality", "stopping", "verification")}


def verify_protocol(config, *, calibration=None):
    if not is_mpt(config):
        return None
    from .surrogate import digest
    p = config["protocol"]
    if p["mode"] == "formal":
        directory = Path(p["screening_run"])
        report_path = directory / "domain-screening.json"
        calibration_path = Path(p.get("calibration_file", directory / "protocol-calibration.json"))
        if file_sha256(report_path) != p["screening_sha256"]:
            raise ConfigurationError("pilot evidence hash differs from frozen protocol")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if calibration is None:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        pilot = load_config(directory / "config.frozen.yaml")
        if (report["status"] != "success" or not report["complete"] or report["coverage"]["requests"] > 80
                or report["coverage"]["uniform_lhs_requests"] != 64
                or report["config_hash"] != pilot.config_hash
                or report["problem_id"] != config["problem"]["id"]
                or any(pilot.to_dict()[k] != config.to_dict()[k] for k in ("design", "geometry", "flow", "xfoil"))
                or calibration["screening_sha256"] != p["screening_sha256"]
                or calibration["settings"] != protocol_settings(config)
                or p["calibration_status"] != "frozen"):
            raise ConfigurationError("formal protocol is not bound to completed pilot and calibrated settings")
        # All required decisions are explicit, signed with their evidence paths.
        _validate_decisions(calibration["decisions"])
        return digest(calibration)
    return digest({"settings": protocol_settings(config), "mode": p["mode"], "calibration_status": p["calibration_status"]})


def _validate_decisions(decisions):
    required = {"training_sample_count", "review_thresholds", "loo_thresholds", "panel_repeat_thresholds", "failure_guard"}
    if set(decisions) != required:
        raise ConfigurationError("calibration needs explicit evidence/reason for every required decision")
    for value in decisions.values():
        if (not isinstance(value, dict) or set(value) != {"reason", "evidence"}
                or not isinstance(value["reason"], str) or not value["reason"].strip()
                or not isinstance(value["evidence"], str) or not value["evidence"].strip()):
            raise ConfigurationError("calibration decisions require nonempty reason and evidence")


def freeze_protocol(screening_run, trial_values, decisions, *, calibration_file=None):
    """Record reviewed calibration; never infer approval or tune from trial labels.

    Returns a validated config to save under a NEW name. Existing pilot evidence
    and prior calibration are never overwritten. A revision may use an explicit
    new calibration_file bound to the same immutable pilot. It requires a new
    run, and does not change the protocol of any existing run.
    """
    _validate_decisions(decisions)
    directory = Path(screening_run).resolve()
    values = trial_values.to_dict() if hasattr(trial_values, "to_dict") else trial_values
    from copy import deepcopy
    values = deepcopy(values)
    values["protocol"] = {"mode": "formal", "screening_run": str(directory),
        "screening_sha256": file_sha256(directory / "domain-screening.json"), "calibration_status": "frozen"}
    if calibration_file is not None:
        values["protocol"]["calibration_file"] = str(Path(calibration_file).resolve())
    config = FrozenConfig(values)
    calibration = {"schema_version": "2.0", "screening_sha256": values["protocol"]["screening_sha256"],
                   "settings": protocol_settings(config), "decisions": decisions}
    path = Path(values["protocol"].get("calibration_file", directory / "protocol-calibration.json"))
    if path.exists():
        raise FileExistsError("pilot calibration is already frozen; use a new study for a changed protocol")
    # Validate against the same checks before making this record durable.
    report = json.loads((directory / "domain-screening.json").read_text(encoding="utf-8"))
    if report["status"] != "success" or not report["complete"]:
        raise ConfigurationError("cannot freeze calibration from an incomplete pilot")
    verify_protocol(config, calibration=calibration)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(calibration, stream, indent=2, allow_nan=False)
        stream.write("\n")
    verify_protocol(config)
    return config
