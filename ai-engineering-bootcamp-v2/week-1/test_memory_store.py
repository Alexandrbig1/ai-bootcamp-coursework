#!/usr/bin/env python3
"""Week 4 store tests against local Postgres, with no model calls: write, upsert, forget one,
forget all and two users kept apart, plus bad input, a store that's down, the schema retry and
the connection limits.

Run: .venv/bin/python test_memory_store.py
Needs DATABASE_URL (from .env) pointing at local Postgres. If it's missing or not local, the tests
are skipped with a message, so they can never write to a hosted database. Every test uses its own
throwaway user IDs, and all of them are forgotten at the end, whatever happens.
"""

import os
import sys
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from psycopg import sql

import memory_store as store
from test_all_stages import check

# pylint: disable=protected-access  # the retry and limits tests look inside the store on purpose

RUN = uuid.uuid4().hex[:8]  # one random tag per run, in every test user and session ID
SESSION_A = f"test-{RUN}-session-a"
SESSION_B = f"test-{RUN}-session-b"
DEAD_URL = "postgresql://nobody@127.0.0.1:1/nothing"  # nothing listens on port 1: refused at once
_test_users: list[str] = []


def new_user(label: str) -> str:
    """A throwaway user ID for this run, recorded so the cleanup can forget it."""

    user_id = f"test-{RUN}-{label}"
    _test_users.append(user_id)
    return user_id


def write(user_id: str, key: str, value: str, session_id: str = SESSION_A) -> None:
    """remember() with the tests' own source and reason."""

    store.remember(user_id, key, value, "test", session_id, f"test sets {key}")


def raises(error: type[Exception], call: Callable[[], object]) -> Exception | None:
    """The exception that call() raised if it is an `error`, else None."""

    try:
        call()
    except error as exc:
        return exc
    return None


def values_of(user_id: str) -> list[tuple[str, str]]:
    """(key, value) of every fact stored for a user, sorted by key."""

    return [(fact.key, fact.value) for fact in store.get_memory(user_id)]


def test_write() -> bool:
    """Write: a fact comes back with its value, source, session, reason and a fresh timestamp"""

    user = new_user("write")
    before = datetime.now(timezone.utc)
    write(user, "answer_style", "short bullet points")
    facts = store.get_memory(user)
    ok = check("one fact", len(facts) == 1, f"{len(facts)} fact(s) stored")
    if not facts:
        return False
    fact = facts[0]
    pair = (fact.key, fact.value)
    ok &= check("value", pair == ("answer_style", "short bullet points"), f"stored {pair}")
    provenance = (fact.source, fact.session_id, fact.reason)
    expected = ("test", SESSION_A, "test sets answer_style")
    ok &= check("provenance", provenance == expected, f"source, session_id, reason = {provenance}")
    fresh = abs(fact.updated_at - before) < timedelta(minutes=1)
    ok &= check("updated_at", fresh, f"updated_at = {fact.updated_at.isoformat()}")
    return ok


def test_upsert() -> bool:
    """Upsert: writing a key again replaces it, so there's one row and the newest value wins"""

    user = new_user("upsert")
    write(user, "answer_style", "short bullet points", SESSION_A)
    first = store.get_memory(user)[0].updated_at
    time.sleep(0.01)  # so the second write's timestamp is visibly later
    write(user, "answer_style", "numbered steps", SESSION_B)
    facts = store.get_memory(user)
    ok = check("one row", len(facts) == 1, f"{len(facts)} row(s) for answer_style")
    fact = facts[0]
    ok &= check("newest value", fact.value == "numbered steps", f"value = {fact.value!r}")
    ok &= check("new session", fact.session_id == SESSION_B, f"session_id = {fact.session_id}")
    moved = f"updated_at {first.isoformat()} -> {fact.updated_at.isoformat()}"
    ok &= check("timestamp", fact.updated_at > first, moved)
    return ok


def test_forget_one() -> bool:
    """Forget one key: only that fact goes, and forgetting it again removes nothing"""

    user = new_user("forget-one")
    write(user, "answer_style", "short bullet points")
    write(user, "role", "field engineer, Support")
    removed = store.forget(user, "role")
    ok = check("removed", removed == 1, f"forget(user, 'role') removed {removed}")
    left = values_of(user)
    ok &= check("rest kept", left == [("answer_style", "short bullet points")], f"left: {left}")
    again = store.forget(user, "role")
    ok &= check("again", again == 0, f"forgetting it again removed {again}")
    return ok


def test_forget_all() -> bool:
    """Forget everything: with no key, every fact of that user goes"""

    user = new_user("forget-all")
    write(user, "answer_style", "short bullet points")
    write(user, "role", "field engineer, Support")
    write(user, "office", "Austin")
    removed = store.forget(user)
    ok = check("removed", removed == 3, f"forget(user) removed {removed}")
    left = values_of(user)
    ok &= check("nothing left", left == [], f"left: {left}")
    return ok


def test_users_apart() -> bool:
    """Two users: same key, separate values, and forgetting one leaves the other alone"""

    alice, bob = new_user("alice"), new_user("bob")
    write(alice, "role", "field engineer, Support")
    write(bob, "role", "sales engineer")
    alice_has, bob_has = values_of(alice), values_of(bob)
    ok = check("alice", alice_has == [("role", "field engineer, Support")], f"alice: {alice_has}")
    ok &= check("bob", bob_has == [("role", "sales engineer")], f"bob: {bob_has}")
    store.forget(alice)
    bob_after = values_of(bob)
    detail = f"after forgetting alice, bob still has {bob_after}"
    ok &= check("bob untouched", bob_after == [("role", "sales engineer")], detail)
    return ok


def test_bad_input() -> bool:
    """Bad input: no read or write without a valid ID, and an empty key never means 'all'"""

    user = new_user("bad-input")
    write(user, "role", "field engineer, Support")
    bad_ids = ["", "ab", "Demo-User", "demo user", "x" * 41, "demo-user\n", None]
    rejected = [bad for bad in bad_ids if raises(ValueError, lambda b=bad: store.get_memory(b))]
    detail = f"{len(rejected)}/{len(bad_ids)} bad user_ids rejected"
    ok = check("user_ids", len(rejected) == len(bad_ids), detail)
    attempts = {
        "bad session_id": lambda: store.remember(user, "role", "x", "test", "Session 1", "r"),
        "bad key": lambda: store.remember(user, "Role!", "x", "test", SESSION_A, "r"),
        "81-char value": lambda: store.remember(user, "role", "x" * 81, "test", SESSION_A, "r"),
        "blank value": lambda: store.remember(user, "role", "   ", "test", SESSION_A, "r"),
        "empty key in forget": lambda: store.forget(user, ""),
    }
    for name, attempt in attempts.items():
        rejected_it = raises(ValueError, attempt) is not None
        ok &= check(name, rejected_it, f"{name}: {'ValueError' if rejected_it else 'ACCEPTED'}")
    left = values_of(user)
    ok &= check("row unchanged", left == [("role", "field engineer, Support")], f"stored: {left}")
    return ok


def test_store_down() -> bool:
    """Store down: one exception type that names only the error's kind, never the URL"""

    with patch.dict(os.environ, {"DATABASE_URL": DEAD_URL}):
        down = raises(store.StoreUnavailable, lambda: store.get_memory(new_user("down")))
    message = str(down) if down else ""
    ok = check("raises", down is not None, f"StoreUnavailable({message!r})")
    leaked = any(part in message for part in ("127.0.0.1", "nobody", "nothing", "port"))
    ok &= check("kind only", bool(message) and not leaked, "no host, user or database in it")
    hidden = down is not None and down.__cause__ is None and down.__suppress_context__
    ok &= check("no chain", hidden, "the raw psycopg error isn't chained into tracebacks")
    with patch.dict(os.environ):
        del os.environ["DATABASE_URL"]
        missing = raises(store.StoreUnavailable, store.ping)
    detail = f"without DATABASE_URL: StoreUnavailable({str(missing)!r})"
    ok &= check("unset", str(missing) == "DATABASE_URL is not set", detail)
    return ok


def test_schema_retry() -> bool:
    """Schema retry: if startup can't create the table, the next call that gets through does"""

    schema = f"test_{RUN}"  # an empty schema of our own, so the real table is never touched
    with store._session() as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        options = f"{store.SESSION_OPTIONS} -c search_path={schema}"
        with patch.object(store, "SESSION_OPTIONS", options):
            store._schema_ready.clear()  # as if this process had just started
            with patch.dict(os.environ, {"DATABASE_URL": DEAD_URL}):
                startup = raises(store.StoreUnavailable, store.ensure_schema)
            failed = startup is not None and not store._schema_ready.is_set()
            ok = check("startup", failed, f"ensure_schema() raised StoreUnavailable({startup})")
            user = new_user("retry")
            write(user, "office", "Austin")
            stored = values_of(user)
            ok &= check("next call", stored == [("office", "Austin")], f"write, then read {stored}")
            with store._session() as conn:
                made = conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_tables"
                    " WHERE schemaname = %s AND tablename = 'memory_facts')",
                    (schema,),
                ).fetchone()[0]
            ok &= check("table made", made, f"memory_facts now exists in the empty {schema}")
    finally:
        with store._session() as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        store._schema_ready.clear()  # the next call checks the real table again
    return ok


def test_session_limits() -> bool:
    """Connection limits: 5 s to connect, 5 s per statement, and timestamps in UTC"""

    with store._session() as conn:
        statement_timeout = conn.execute("SHOW statement_timeout").fetchone()[0]
        time_zone = conn.execute("SHOW TimeZone").fetchone()[0]
        connect_timeout = conn.info.get_parameters().get("connect_timeout")
    ok = check("statement", statement_timeout == "5s", f"statement_timeout = {statement_timeout}")
    ok &= check("time zone", time_zone == "UTC", f"TimeZone = {time_zone}")
    ok &= check("connect", connect_timeout == "5", f"connect_timeout = {connect_timeout}")
    return ok


TESTS = [
    test_write,
    test_upsert,
    test_forget_one,
    test_forget_all,
    test_users_apart,
    test_bad_input,
    test_store_down,
    test_schema_retry,
    test_session_limits,
]


def cleanup() -> None:
    """Forget every test user this run made, even after a failure."""

    try:
        removed = sum(store.forget(user_id) for user_id in _test_users)
        print(f"\nCleanup: forgot {removed} leftover fact(s) of {len(_test_users)} test users")
    except store.StoreUnavailable as exc:
        print(f"\nCleanup failed ({exc}): forget the user IDs starting test-{RUN}- by hand")


def main() -> int:
    """Skip unless DATABASE_URL is local; run every test in order, clean up, print a summary."""

    if not os.getenv("DATABASE_URL"):
        print("SKIPPED: DATABASE_URL is not set. The store tests need a local Postgres database.")
        return 0
    if not store.database_is_local():
        print("SKIPPED: DATABASE_URL isn't local. Store tests only write to local Postgres.")
        return 0

    results: list[tuple[str, bool]] = []
    try:
        for test in TESTS:
            print(f"\n=== {test.__doc__} ===")
            try:
                results.append((test.__name__, test()))
            except Exception as exc:  # pylint: disable=broad-exception-caught
                print(f"  [FAIL] raised {type(exc).__name__}: {exc}")
                results.append((test.__name__, False))
    finally:
        cleanup()

    print("\n" + "=" * 40 + "\nSUMMARY")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
