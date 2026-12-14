"""Consistent copies of an environment database."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self


class SnapshotError(ValueError):
    pass


def _check(path: Path) -> None:
    try:
        with closing(sqlite3.connect(path)) as db:
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise SnapshotError("integrity check failed")
    except sqlite3.DatabaseError as error:
        raise SnapshotError(f"not a database: {error}") from error


class Snapshot:
    """Immutable database bytes. digest identifies these bytes, not logical equality."""

    def __init__(self, data: bytes) -> None:
        self.data = bytes(data)
        self.digest = hashlib.sha256(self.data).hexdigest()

    @classmethod
    def capture(cls, path: Path) -> Self:
        """Uses SQLite's backup API, so committed data still in the WAL is included."""
        if not path.is_file():
            raise FileNotFoundError(path)
        with TemporaryDirectory() as directory:
            copy = Path(directory) / "snapshot.db"
            with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as target:
                source.backup(target)
                target.execute("PRAGMA journal_mode = DELETE")  # one self-contained file
            return cls(copy.read_bytes())

    def restore(self, destination: Path) -> Path:
        """Write a new database. Refuses to overwrite an existing one."""
        leftovers = [Path(f"{destination}{suffix}") for suffix in ("-wal", "-shm", "-journal")]
        if any(p.exists() for p in leftovers):
            raise FileExistsError(f"stale database files beside {destination}")
        with destination.open("xb") as handle:
            handle.write(self.data)
        try:
            _check(destination)
            with closing(sqlite3.connect(destination)) as db:
                db.execute("PRAGMA journal_mode = WAL")
        except BaseException:
            destination.unlink()
            raise
        return destination

    def save(self, path: Path) -> None:
        with path.open("xb") as handle:
            handle.write(self.data)

    @classmethod
    def load(cls, path: Path, expected_digest: str) -> Self:
        snapshot = cls(path.read_bytes())
        if snapshot.digest != expected_digest:
            raise SnapshotError("snapshot does not match its recorded digest")
        return snapshot
