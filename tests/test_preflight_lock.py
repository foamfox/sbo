"""Preflight keeps pip/editable packages visible when Conda explicit export refuses them."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from test_evaluator import lab


def test_split_conda_pip_lock_fallback(lab,monkeypatch):
    path=Path(__file__).resolve().parents[1]/"scripts/01_preflight.py"
    spec=importlib.util.spec_from_file_location("preflight_lock_test",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if "export" in command:
            return SimpleNamespace(returncode=1,stdout=b"",stderr=b"environment contains external packages")
        if "list" in command:
            return SimpleNamespace(returncode=0,stdout=b"@EXPLICIT\nhttps://example.invalid/local-package.conda\n",stderr=b"")
        return SimpleNamespace(returncode=0,stdout=b"-e D:/codex/sbo\n",stderr=b"")
    monkeypatch.setattr(module.subprocess,"run",run)
    result=module.export_environment_lock(lab)
    assert len(calls)==3 and result["format"] == "conda-explicit-plus-pip-freeze"
    assert "@EXPLICIT" in Path(result["path"]).read_text()
    assert "-e D:/codex/sbo" in Path(result["pip"]["path"]).read_text()
