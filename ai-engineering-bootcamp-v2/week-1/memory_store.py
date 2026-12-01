"""Week 4 memory store: durable per-user facts in Postgres, and the only code that touches them.

The memory API is three functions: get_memory, remember and forget. Each one takes a user_id, so
there is no global memory. In the app, remember() is called only through the write gate in
memory_gate.py. DATABASE_URL comes from the environment. Every connection is short-lived, with a
connect timeout and a statement timeout, and any database failure surfaces as StoreUnavailable,
which names only the error's kind: callers handle one error type and never pass raw database
errors on (those can name the host, the user and the database).

ensure_schema() runs at startup and ping() serves /health. If the table can't be created at
startup, the next store call that reaches the database creates it.
"""

import os
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import class_row

# Same as rag.py: load .env from this folder. It never overwrites a variable that is already set.
load_dotenv(Path(__file__).resolve().parent / ".env")

ID_PATTERN = r"^[a-z0-9-]{3,40}$"  # user_id and session_id; the API validates with it too
KEY_PATTERN = r"^[a-z_]{1,40}$"  # only the shape: the gate decides which keys are allowed
MAX_VALUE_CHARS = 80
MAX_SOURCE_CHARS = 40
MAX_REASON_CHARS = 200

CONNECT_TIMEOUT_S = 5
PING_CONNECT_TIMEOUT_S = 2  # /health must answer quickly even when the database doesn't
# Sent with every connection: a stuck query fails after 5 s instead of hanging /ask, and
# timestamps come back in UTC both locally and on Render.
SESSION_OPTIONS = "-c statement_timeout=5s -c TimeZone=UTC"

SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS memory_facts (
    user_id    TEXT        NOT NULL,
    key        TEXT        NOT NULL,
    value      TEXT        NOT NULL,
    source     TEXT        NOT NULL,
    session_id TEXT        NOT NULL,
    reason     TEXT        NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, key)
)"""

# One row per (user_id, key): writing a key again replaces it, so the newest value wins.
UPSERT_SQL = """\
INSERT INTO memory_facts (user_id, key, value, source, session_id, reason)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (user_id, key) DO UPDATE SET
    value = EXCLUDED.value,
    source = EXCLUDED.source,
    session_id = EXCLUDED.session_id,
    reason = EXCLUDED.reason,
    updated_at = now()"""

SELECT_SQL = """\
SELECT key, value, source, session_id, reason, updated_at
FROM memory_facts
WHERE user_id = %s
ORDER BY key"""

_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

_schema_ready = threading.Event()  # set once this process knows the table exists
_schema_lock = threading.Lock()


class StoreUnavailable(Exception):
    """The database is unset, unreachable or failed; the message names only the error's kind."""


@dataclass(frozen=True)
class Fact:
    """One remembered fact about a user: its value, where it came from, and when it was written."""

    key: str
    value: str
    source: str
    session_id: str
    reason: str
    updated_at: datetime


def get_memory(user_id: str) -> list[Fact]:
    """Every fact stored for this user, sorted by key: an empty list if there are none."""

    _check_id("user_id", user_id)
    with _session() as conn:
        cursor = conn.cursor(row_factory=class_row(Fact))
        return cursor.execute(SELECT_SQL, (user_id,)).fetchall()


def remember(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    user_id: str, key: str, value: str, source: str, session_id: str, reason: str
) -> None:
    """Store one fact for this user, replacing any earlier value of the same key."""

    _check_id("user_id", user_id)
    _check_id("session_id", session_id)
    _check_key(key)
    _check_text("value", value, MAX_VALUE_CHARS)
    _check_text("source", source, MAX_SOURCE_CHARS)
    _check_text("reason", reason, MAX_REASON_CHARS)
    with _session() as conn:
        conn.execute(UPSERT_SQL, (user_id, key, value, source, session_id, reason))


def forget(user_id: str, key: str | None = None) -> int:
    """Delete one fact, or every fact of this user when key is None. Returns how many went."""

    _check_id("user_id", user_id)
    if key is not None:  # not `if key:`, so an empty key can never mean "forget everything"
        _check_key(key)
    with _session() as conn:
        if key is None:
            cursor = conn.execute("DELETE FROM memory_facts WHERE user_id = %s", (user_id,))
        else:
            cursor = conn.execute(
                "DELETE FROM memory_facts WHERE user_id = %s AND key = %s", (user_id, key)
            )
        return cursor.rowcount


def ensure_schema() -> None:
    """Create the table if it's missing (run at startup). Raises StoreUnavailable if it can't."""

    with _session():
        pass


def ping() -> None:
    """A quick SELECT 1 for /health (2 s to connect). Raises StoreUnavailable if it fails."""

    with _session(connect_timeout_s=PING_CONNECT_TIMEOUT_S) as conn:
        conn.execute("SELECT 1")


def database_is_local() -> bool:
    """True if DATABASE_URL points at this machine: tests and checks write test rows only then."""

    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    try:
        params = conninfo_to_dict(url)
    except psycopg.Error:
        return False
    for name in ("host", "hostaddr"):
        for host in str(params.get(name) or "").split(","):
            host = host.strip()  # no host at all means the default local socket
            if host and host not in _LOCAL_HOSTS and not host.startswith("/"):
                return False
    return True


@contextmanager
def _session(connect_timeout_s: int = CONNECT_TIMEOUT_S) -> Iterator[psycopg.Connection]:
    """A short-lived connection with the table in place; database errors become StoreUnavailable."""

    url = os.getenv("DATABASE_URL")
    if not url:
        raise StoreUnavailable("DATABASE_URL is not set")
    try:
        with psycopg.connect(
            url, connect_timeout=connect_timeout_s, options=SESSION_OPTIONS, autocommit=True
        ) as conn:
            _ensure_table(conn)
            yield conn
    # Keep only the kind, and drop the chained original: its text can name the host and user.
    except psycopg.Error as exc:
        raise StoreUnavailable(type(exc).__name__) from None


def _ensure_table(conn: psycopg.Connection) -> None:
    """Create the table once per process: at startup, or on the first call that gets through."""

    if _schema_ready.is_set():
        return
    with _schema_lock:  # two first requests at once must not both run CREATE TABLE
        if not _schema_ready.is_set():
            conn.execute(SCHEMA_SQL)
            _schema_ready.set()


def _check_id(name: str, value: object) -> None:
    """Reject a user_id or session_id that doesn't match ID_PATTERN (fullmatch: no trailing \\n)."""

    if not isinstance(value, str) or not re.fullmatch(ID_PATTERN, value):
        raise ValueError(f"{name} must match {ID_PATTERN}")


def _check_key(key: object) -> None:
    """Reject a key that isn't a short snake_case name."""

    if not isinstance(key, str) or not re.fullmatch(KEY_PATTERN, key):
        raise ValueError(f"key must match {KEY_PATTERN}")


def _check_text(name: str, value: object, max_chars: int) -> None:
    """Reject empty or over-long text, so every row stays small."""

    if not isinstance(value, str) or not value.strip() or len(value) > max_chars:
        raise ValueError(f"{name} must be non-empty text of at most {max_chars} characters")
