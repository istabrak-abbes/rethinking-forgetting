"""Read-only monitoring must distinguish missing artifacts from job state."""
import json
import subprocess
from unittest.mock import patch

from scripts.monitor_review_cycle import keep_watching, progress, snapshot


def test_artifact_states_do_not_claim_execution_state(tmp_path):
    complete, partial, missing = [tmp_path / f"{name}.json"
                                  for name in ("complete", "partial", "missing")]
    complete.write_text(json.dumps({"status": "complete"}))
    partial.write_text(json.dumps({"status": "running", "cells": [1, 2]}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"output": str(p)} for p in (complete, partial, missing)]))
    result = progress(manifest, tmp_path)
    assert result["complete"] == 1
    assert result["no_audit_file"] == 1
    assert result["partial_audits"] == [{"path": "partial.json", "cells": 2}]
    assert "running" not in result and "not_started" not in result


def test_transient_query_failure_keeps_monitor_alive():
    assert keep_watching({"queue": [], "queue_error": "controller unavailable"})
    assert keep_watching({"queue": ["123|RUNNING"], "queue_error": ""})
    assert not keep_watching({"queue": [], "queue_error": ""})


def test_query_timeout_is_observation_failure_not_completion():
    with patch("scripts.monitor_review_cycle.MANIFESTS", ()), patch(
        "scripts.monitor_review_cycle.subprocess.run",
        side_effect=subprocess.TimeoutExpired("squeue", 20),
    ):
        result = snapshot()
    assert result["queue_error"]
    assert keep_watching(result)


def test_nonzero_query_without_stderr_is_still_an_error():
    with patch("scripts.monitor_review_cycle.MANIFESTS", ()), patch(
        "scripts.monitor_review_cycle.subprocess.run",
        return_value=subprocess.CompletedProcess("squeue", 1, "", ""),
    ):
        result = snapshot()
    assert result["queue_error"] == "squeue exited 1"
    assert keep_watching(result)
