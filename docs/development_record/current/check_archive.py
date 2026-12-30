"""Check this documentation snapshot; never import SBO or launch experiments."""
from __future__ import annotations

import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

CURRENT = Path(__file__).resolve().parent
ROOT = CURRENT.parents[2]
EVIDENCE = CURRENT / "evidence"
MARKER = b"<!-- legacy-snapshot-body -->\n"


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8-sig"))


def digest(data):
    return sha256(data).hexdigest()


def check_archive():
    errors = []
    checks = {}

    def check(name, passed, detail=None):
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            errors.append(name)

    legacy = read("legacy_snapshot.json")
    exact, normalized, mismatches = [], [], []
    for name, expected in legacy["files"].items():
        data = (ROOT / name).read_bytes()
        if name == "docs/development_record/README.md":
            if MARKER not in data:
                mismatches.append(name)
                continue
            data = data.split(MARKER, 1)[1]
        if digest(data) == expected:
            exact.append(name)
        elif digest(data.replace(b"\r\n", b"\n")) == legacy["normalized_lf_sha256"][name]:
            normalized.append(name)
        else:
            mismatches.append(name)
    check("legacy_snapshot_preserved", not mismatches,
          {"files": len(legacy["files"]), "exact_worktree_matches": len(exact),
           "line_ending_equivalent_matches": len(normalized), "differences": mismatches})

    inventory = read("source_inventory.json")
    changed, ast_differences = [], []
    for row in inventory["files"]:
        path = ROOT / row["path"]
        data = path.read_bytes()
        if digest(data.replace(b"\r\n", b"\n")) != row["normalized_lf_sha256"]:
            changed.append(row["path"])
        tree = ast.parse(data.decode("utf-8-sig"), filename=row["path"])
        functions = [(n.name, n.lineno) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        classes = [(n.name, n.lineno) for n in tree.body if isinstance(n, ast.ClassDef)]
        if (functions != [(n["name"], n["line"]) for n in row["functions"]]
                or classes != [(n["name"], n["line"]) for n in row["classes"]]):
            ast_differences.append(row["path"])
    check("implementation_and_ast_match", not changed and not ast_differences,
          {"files": len(inventory["files"]), "changed": changed, "ast_differences": ast_differences})
    expected = {p.relative_to(ROOT).as_posix() for base in ("src/sbo", "scripts", "tests")
                for p in (ROOT / base).glob("*.py")}
    check("source_inventory_complete", expected == {r["path"] for r in inventory["files"]}, inventory["counts"])
    catalogue = (CURRENT / "05_各文件功能.md").read_text(encoding="utf-8")
    check("file_catalogue_complete", all(Path(p).name in catalogue for p in expected))

    missing, local_only, links = [], [], 0
    documents = [ROOT / "README.md", ROOT / "docs/development_record/README.md", *CURRENT.glob("*.md")]
    for path in documents:
        text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8-sig"), flags=re.S)
        for href in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            href = href.strip().strip("<>")
            if urlsplit(href).scheme or href.startswith("#"):
                continue
            links += 1
            target = (path.parent / unquote(href.split("#")[0])).resolve()
            if not target.exists():
                missing.append({"file": path.relative_to(ROOT).as_posix(), "target": href})
            elif target.is_relative_to(ROOT / "runs"):
                local_only.append({"file": path.relative_to(ROOT).as_posix(), "target": href})
    check("documentation_links", not missing and not local_only,
          {"documents": len(documents), "links": links, "missing": missing, "local_only": local_only})

    tests = read("historical_tests.json")
    junit_details = []
    for run in tests["runs"]:
        path = EVIDENCE / run["archived_file"]
        cases = ET.parse(path).findall(".//testcase")
        outcomes = {"tests": len(cases), **{k: sum(c.find(tag) is not None for c in cases)
                    for k, tag in (("failures", "failure"), ("errors", "error"), ("skipped", "skipped"))}}
        junit_details.append({"file": path.name, **outcomes})
        check("historical_junit_" + path.stem,
              digest(path.read_bytes()) == run["sha256"] and all(outcomes[k] == run[k] for k in outcomes), outcomes)
    check("historical_test_scope", sum(r["tests"] for r in junit_details) == 350
          and tests["rerun_now"] is False and tests["all_recorded_source_hashes_match"] is True)

    messages = read("public_messages.json")
    invalid = []
    for thread in messages["threads"]:
        for message in thread["messages"]:
            if message["role"] not in ("user", "assistant") or (
                message["role"] == "assistant" and message["phase"] not in ("commentary", "final", "final_answer")):
                invalid.append(thread["thread_id"])
    check("public_message_roles_and_phases", not invalid,
          {"messages": sum(len(t["messages"]) for t in messages["threads"]), "invalid": invalid})
    check("message_source_gaps_explicit", all(t["source_found"] or not t["messages"] for t in messages["threads"]),
          [t["project_role"] for t in messages["threads"] if not t["source_found"]])

    summaries = read("run_summaries.json")["records"]
    first = summaries["initial_trial"]["data"]
    recovery = summaries["recovery_trial"]["data"]
    check("negative_result_and_quality_limits_preserved",
          first["m5_passed"] is False and first["test_labels_unsealed"] is False
          and recovery["m5_passed"] is False and recovery["status"] == "failed"
          and recovery["p4_acceptance"]["status"] == "passed"
          and recovery["test_coverage"] == {"requests": 32, "accepted": 13, "failed": 19})

    original_sources = []
    original_differences = []
    for row in summaries.values():
        source = ROOT / row["source"]
        if source.is_file():
            original_sources.append(row["source"])
            if digest(source.read_bytes()) != row["source_sha256"]:
                original_differences.append(row["source"])
    check("available_original_run_sources_unchanged", not original_differences,
          {"available_sources": len(original_sources), "differences": original_differences,
           "note": "Original runs are local-only; absence on a GitHub checkout is expected."})

    parsed = 0
    findings = []
    patterns = {
        "token": r"\b(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})",
        "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        "authorization": r"(?i)authorization\s*:\s*(?:bearer|basic)\s+[A-Za-z0-9+/=_-]{16,}",
    }
    for path in CURRENT.rglob("*"):
        if not path.is_file() or path.name == "archive_check.json":
            continue
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".json":
            json.loads(text)
            parsed += 1
        for category, pattern in patterns.items():
            if re.search(pattern, text):
                findings.append({"file": path.relative_to(CURRENT).as_posix(), "category": category})
    check("evidence_json_parses", parsed >= 6, parsed)
    check("credential_pattern_scan", not findings, findings)
    result = {"archive_date": "2026-12-30", "implementation_base_commit": inventory["base_commit"],
              "scope": "Static documentation checks only; no solver, model fitting or pytest rerun.",
              "status": "passed" if not errors else "failed", "checks": checks, "errors": errors}
    (EVIDENCE / "archive_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": len(checks), "errors": errors,
                      "links": links, "python_files": len(inventory["files"])}, ensure_ascii=True))
    return result


if __name__ == "__main__":
    raise SystemExit(0 if check_archive()["status"] == "passed" else 1)
