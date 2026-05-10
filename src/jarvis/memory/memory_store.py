"""Thread-safe SQLite storage primitives for Jarvis persistent memory."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Generator


logger = logging.getLogger(__name__)


class MemoryStore:

    def __init__(self, db_path: Path) -> None:

        print("[MEMORY STORE] BOOT START")

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._lock = threading.RLock()

        self._local = threading.local()

        print(f"[MEMORY STORE] DB PATH: {self.db_path}")

        self._init_db()

        print("[MEMORY STORE] READY")

    # =========================================================
    # CONNECTION
    # =========================================================

    def _get_connection(self) -> sqlite3.Connection:

        if not hasattr(self._local, "conn"):

            print("[MEMORY STORE] Opening SQLite connection")

            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=30,
            )

            conn.execute(
                "PRAGMA journal_mode=WAL;"
            )

            conn.execute(
                "PRAGMA synchronous=NORMAL;"
            )

            conn.execute(
                "PRAGMA foreign_keys=ON;"
            )

            self._local.conn = conn

            print("[MEMORY STORE] SQLite connected")

        return self._local.conn

    # =========================================================
    # CURSOR
    # =========================================================

    @contextmanager
    def get_cursor(
        self,
    ) -> Generator[sqlite3.Cursor, None, None]:

        conn = self._get_connection()

        cursor = conn.cursor()

        try:

            yield cursor

            conn.commit()

        except Exception:

            conn.rollback()

            raise

        finally:

            cursor.close()

    # =========================================================
    # DATABASE INIT
    # =========================================================

    def _init_db(self) -> None:

        print("[MEMORY STORE] Initializing database")

        with self.get_cursor() as cursor:

            # =================================================
            # MEMORIES TABLE
            # =================================================

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance_score REAL NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    feedback_score REAL DEFAULT 0.0,
                    tags TEXT NOT NULL,
                    attributes TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed TEXT NOT NULL
                )
                """
            )

            # =================================================
            # INDEXES
            # =================================================

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_type
                ON memories(memory_type)
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_category
                ON memories(category)
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_last_accessed
                ON memories(last_accessed)
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_importance
                ON memories(importance_score)
                """
            )

            # =================================================
            # PROFILE TABLE
            # =================================================

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS profile (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

        print("[MEMORY STORE] Database initialized")

    # =========================================================
    # CLOSE
    # =========================================================

    def close(self) -> None:

        try:

            if hasattr(self._local, "conn"):

                self._local.conn.close()

                del self._local.conn

                print(
                    "[MEMORY STORE] SQLite closed"
                )

        except sqlite3.Error as exc:

            logger.debug(
                "Ignoring SQLite close error: %s",
                exc,
            )