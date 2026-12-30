"""Independent bounded NACA4 pilot; resume retains requests, outcomes and budget."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from sbo.baseline import run_baseline
from sbo.evaluator import Evaluator
from sbo.screening import run_screening
from sbo.stages import resolve_run, run_ownership


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/naca4_mpt.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--review-eval-id")
    parser.add_argument("--review-decision", choices=("accept", "reject"))
    parser.add_argument("--review-reason")
    args = parser.parse_args()
    try:
        if not args.resume:
            spec = importlib.util.spec_from_file_location("sbo_preflight", PROJECT / "scripts/01_preflight.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if module.main(["--config", str(args.config), "--run-id", args.run_id]):
                return 2
        directory = resolve_run(PROJECT, args.run_id)
        review = (args.review_eval_id, args.review_decision, args.review_reason)
        if any(review):
            if not all(review) or not args.resume:
                parser.error("review requires all three fields and --resume")
            with Evaluator(directory) as evaluator, run_ownership(evaluator.store):
                evaluator.review(*review)
        run_baseline(directory, resume=args.resume)
        report = run_screening(directory, resume=args.resume, stop_after=args.stop_after)
        print(json.dumps({k: v for k, v in report.items() if k != "requests"}, indent=2))
        return 0
    except (KeyboardInterrupt, Exception) as exc:
        print(json.dumps({"status": getattr(exc, "status", "failed"), "reason": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
