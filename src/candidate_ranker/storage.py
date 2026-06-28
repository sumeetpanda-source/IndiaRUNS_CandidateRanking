"""Candidate storage abstractions.

SQLite is the local/offline implementation. Production systems can implement the
same protocol over Postgres, a warehouse, object storage, or a feature store.
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

CANDIDATE_ID_RE = re.compile(r'"candidate_id"\s*:\s*"(CAND_\d{7})"')


class CandidateRepository(Protocol):
    def iter_candidates(self) -> Iterator[dict[str, Any]]:
        """Yield complete candidate records."""

    def count(self) -> int:
        """Return the candidate count."""


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


class SQLiteCandidateRepository:
    """Lossless local candidate store backed by SQLite."""

    def __init__(self, database_path: str | Path):
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=60)
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA cache_size=-65536")
        return connection

    @staticmethod
    def _fingerprint(source: Path) -> str:
        stat = source.stat()
        return f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"

    def is_current(self, source_path: str | Path) -> bool:
        source = Path(source_path)
        if not self.path.exists():
            return False
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM metadata WHERE key = 'source_fingerprint'"
                ).fetchone()
            return bool(row and row[0] == self._fingerprint(source))
        except sqlite3.DatabaseError:
            return False

    def import_jsonl(
        self,
        source_path: str | Path,
        *,
        force: bool = False,
        batch_size: int = 1_000,
    ) -> int:
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(source)
        if not force and self.is_current(source):
            return self.count()

        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.executescript(
                """
                DROP TABLE IF EXISTS candidates;
                DROP TABLE IF EXISTS metadata;
                CREATE TABLE candidates (
                    candidate_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID;
                """
            )
            batch: list[tuple[str, str]] = []
            imported = 0
            with _open_text(source) as handle:
                for line_number, line in enumerate(handle, start=1):
                    payload = line.strip()
                    if not payload:
                        continue
                    match = CANDIDATE_ID_RE.search(payload[:256])
                    if not match:
                        raise ValueError(f"Missing candidate_id on JSONL line {line_number}")
                    batch.append((match.group(1), payload))
                    if len(batch) >= batch_size:
                        connection.executemany(
                            "INSERT INTO candidates(candidate_id, payload) VALUES (?, ?)",
                            batch,
                        )
                        imported += len(batch)
                        batch.clear()
                if batch:
                    connection.executemany(
                        "INSERT INTO candidates(candidate_id, payload) VALUES (?, ?)",
                        batch,
                    )
                    imported += len(batch)
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES ('source_fingerprint', ?)",
                (self._fingerprint(source),),
            )
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES ('candidate_count', ?)",
                (str(imported),),
            )
            connection.commit()
        return imported

    def iter_candidates(self) -> Iterator[dict[str, Any]]:
        with self._connect() as connection:
            cursor = connection.execute("SELECT payload FROM candidates ORDER BY candidate_id")
            while rows := cursor.fetchmany(512):
                for (payload,) in rows:
                    yield json.loads(payload)

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM candidates").fetchone()
        return int(row[0]) if row else 0


class IterableCandidateRepository:
    """Small-sample adapter used by tests and hosted demos."""

    def __init__(self, candidates: Iterable[dict[str, Any]]):
        self._candidates = list(candidates)

    def iter_candidates(self) -> Iterator[dict[str, Any]]:
        yield from self._candidates

    def count(self) -> int:
        return len(self._candidates)


class ProductionCandidateRepository:
    """Production integration placeholder.

    Implement this protocol with parameterized queries and keyset pagination
    against Postgres, Snowflake, BigQuery, or a feature store. Ranking code only
    depends on `iter_candidates` and `count`, so no scorer changes are needed.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn

    def iter_candidates(self) -> Iterator[dict[str, Any]]:
        raise NotImplementedError(
            "Configure a production repository adapter for this DSN. "
            "Do not load production credentials in the local challenge runner."
        )

    def count(self) -> int:
        raise NotImplementedError("Production repository adapter is not configured.")
