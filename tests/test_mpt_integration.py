"""Opt-in real m/p/t evaluator and hard-exit recovery, isolated from pilot data."""
import os
import subprocess
import sys
import pytest

from test_evaluator import lab
from test_design_mpt import mpt_config
from test_mpt_pipeline import make_mpt_run
from sbo.design import canonicalize_design
from sbo.evaluator import Evaluator

pytestmark = [pytest.mark.integration, pytest.mark.skipif(os.environ.get("SBO_MPT_INTEGRATION") != "1",
    reason="set SBO_MPT_INTEGRATION=1 to launch the real m/p/t solver")]


def test_real_mpt_symmetric_cache_and_variable_thickness(lab,mpt_config):
    if not os.path.isfile(mpt_config["xfoil"]["executable"]): pytest.skip("configured XFOIL unavailable")
    directory, config=make_mpt_run(lab,mpt_config)
    with Evaluator(directory) as e:
        symmetric=e.evaluate([0.,.1,.12],purpose="doe")
        assert symmetric.status == "success"
        assert e.evaluate([0.,.9,.12],purpose="doe").cache_hit
        thick=e.evaluate([.02,.4,.15],purpose="doe")
        assert thick.status == "success" and thick.design_id != symmetric.design_id
        assert e.store.budget_snapshot()["process_launches"] == 2


def test_real_mpt_hard_exit_before_evaluation_commit(lab,mpt_config):
    if not os.path.isfile(mpt_config["xfoil"]["executable"]): pytest.skip("configured XFOIL unavailable")
    directory, config=make_mpt_run(lab,mpt_config)
    code="""
import os,sys
from sbo.evaluator import Evaluator
import sbo.evaluator as module
actual=module.run_xfoil
def crash(*args,**kwargs):
    actual(*args,**kwargs)
    os._exit(73)
module.run_xfoil=crash
with Evaluator(sys.argv[1]) as e:
    e.evaluate([.0237,.436,.127],purpose='doe',evaluation_id='eval_mpt_hard_exit')
"""
    child=subprocess.run([sys.executable,"-c",code,str(directory)],capture_output=True,text=True,timeout=120)
    assert child.returncode == 73, child.stderr
    with Evaluator(directory) as e:
        result=e.resume("eval_mpt_hard_exit")
        assert result.status == "success"
        assert result.design_id == canonicalize_design([.0237,.436,.127],config).design_id
        assert e.store.budget_snapshot()["process_launches"] == 1
