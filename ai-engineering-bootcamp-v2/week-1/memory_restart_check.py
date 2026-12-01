#!/usr/bin/env python3
"""Week 4 restart check: a fact written by one process is read back by a brand-new process.

Run: .venv/bin/python memory_restart_check.py
Process 1 writes one fact and exits. Process 2 starts fresh, with nothing in memory but the code,
reads the fact back from Postgres, and exits. Then this script forgets its throwaway user,
whatever happened. Needs DATABASE_URL pointing at local Postgres (it skips otherwise). No model
calls.
"""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import memory_store as store

KEY, VALUE = "answer_style", "short bullet points"
SESSION_ID = "restart-check-session"
SCRIPT = str(Path(__file__).resolve())


def write(user_id: str) -> int:
    """Process 1: write the fact, then exit."""

    store.remember(user_id, KEY, VALUE, "restart-check", SESSION_ID, "written by process 1")
    print(f"  process 1 (pid {os.getpid()}): wrote {KEY} = {VALUE!r}")
    return 0


def read(user_id: str) -> int:
    """Process 2: read the fact back from the store. Exit 1 if it isn't there."""

    found = {fact.key: fact for fact in store.get_memory(user_id)}.get(KEY)
    if found is None or found.value != VALUE:
        print(f"  process 2 (pid {os.getpid()}): {KEY} is missing")
        return 1
    when = found.updated_at.strftime("%Y-%m-%d %H:%M:%S %Z")
    print(
        f"  process 2 (pid {os.getpid()}): read {KEY} = {found.value!r} "
        f"(source {found.source}, session {found.session_id}, updated {when})"
    )
    return 0


def main() -> int:
    """Run process 1, then process 2, then clean up."""

    if not store.database_is_local():
        print("SKIPPED: DATABASE_URL is missing or not on this machine. This writes only locally.")
        return 0
    if len(sys.argv) == 3 and sys.argv[1] in ("write", "read"):
        return write(sys.argv[2]) if sys.argv[1] == "write" else read(sys.argv[2])

    user_id = f"restart-check-{uuid.uuid4().hex[:8]}"
    # flush=True: when output is piped, Python holds prints back, and the children would go first.
    print(f"Throwaway user {user_id} (this parent is pid {os.getpid()})", flush=True)
    try:
        for step in ("write", "read"):
            done = subprocess.run([sys.executable, SCRIPT, step, user_id], check=False, timeout=60)
            print(f"  that process exited with code {done.returncode}", flush=True)
            if done.returncode != 0:
                print("FAIL")
                return 1
        print("PASS: process 2 read what process 1 wrote, so the fact survives a restart")
        return 0
    finally:
        print(f"Cleanup: forgot {store.forget(user_id)} fact(s) of {user_id}")


if __name__ == "__main__":
    sys.exit(main())
