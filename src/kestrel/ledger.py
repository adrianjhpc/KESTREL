"""SQLite scan state ledger for tracking multi-center MRI reconstructions."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ScanLedger:
    def __init__(self, db_path: str | Path = "kestrel_state.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    scan_key TEXT PRIMARY KEY,
                    profile TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    solver TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metrics_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def upsert(
        self,
        scan_key: str,
        profile: str,
        backend: str,
        solver: str,
        status: str,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(metrics) if metrics is not None else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scans (scan_key, profile, backend, solver, status, metrics_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scan_key) DO UPDATE SET
                    profile=excluded.profile,
                    backend=excluded.backend,
                    solver=excluded.solver,
                    status=excluded.status,
                    metrics_json=excluded.metrics_json,
                    updated_at=excluded.updated_at
                """,
                (scan_key, profile, backend, solver, status, payload, now),
            )

    def list_scans(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scans ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

