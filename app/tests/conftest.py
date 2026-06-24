"""Shared test fixtures: a fresh temp DB and a TestClient with the worker disabled
(tests drain the job queue explicitly via POST /api/jobs/run)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Make `backend` importable when running `python -m pytest tests/` from app/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["AVA_NO_WORKER"] = "1"

from backend import db as dbmod  # noqa: E402
from backend.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    dbmod.configure(str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c
