"""Run the complete candidate flow in its own process and Django configuration."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name != "posix", reason="Archive spool requires POSIX locks. Run tools/test_archive_compose.py")
def test_concurrent_campus_archive_flow():
    if not os.environ.get("IM_ACCOUNTS_TEST_DATABASE_URL"):
        pytest.skip("Set IM_ACCOUNTS_TEST_DATABASE_URL to a disposable PostgreSQL database")
    pytest.importorskip("moto")
    run = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("verify_campus_archive.py")), "--users", "3"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    print(run.stdout)
    assert report["completed_users"] == report["archive"]["settlements_verified"] == 3
    assert report["archive"]["rows_verified"] == 12 and report["archive"]["wav_hashes_verified"] == 6
    assert report["archive"]["local_manifests_processed"] == 12
    assert report["archive"]["verified_percent"] == 100
    assert all(report["http_metrics"][probe]["succeeded"] == 1 for probe in
               ("closed_answer", "closed_asr", "foreign_answer", "foreign_asr"))
