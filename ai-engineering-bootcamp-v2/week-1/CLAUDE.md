# CLAUDE.md: rules for the course service

These rules apply to every Claude Code session in this folder. They live in this file, not in chat, so they survive compaction.

## Secrets

- Never read, print or summarize `.env`, a key or a database URL. Report environment variables only as "set" or "missing".
- Search with the Grep tool. Never run `grep -r` or `grep -R` in Bash here: it would read `.env`.
- Never write or run code that prints a secret, even partly.
- Keys and database URLs live in `.env` locally and in the host's environment settings. Never in git, logs, screenshots or the README.

## Git

- Work only on the current assignment's branch (one branch per assignment).
- Add files by name. Never `git add .` or `git add -A`.
- Run `git status` before every commit and every push. Push only to `origin`.
- Never open a pull request: from a fork, GitHub targets the course repo.
- Never commit `.env`, keys, a live URL, course material (`ASSIGNMENT-*.md`, `data/`), kickoff files (`KICKOFF-*.md`) or run logs (`runs/`).

## How we work

- One numbered step at a time. After each step, report what changed and every model call (provider, model, count, purpose), then wait for "go".
- Unit tests never call a model or a paid API; they use fakes. Anything that calls OpenAI, Gemini or Pinecone runs only when I ask.
- Ask before adding a dependency, and pin it in `requirements.txt`.
- Keep existing behaviour working: `/ask` without `user_id`, `/ingest`, `/debug/retrieve`, `/health`, `/agent` and the existing tests.
- If something fails twice, stop and show me the error.

## Memory

- Memory is on `/ask` only. `/agent` doesn't use it and stays local-only.
- Memory lives in Postgres, in the `memory_facts` table, one row per (`user_id`, `key`), and only `memory_store.py` touches it. `DATABASE_URL` comes from the environment: local Postgres for development and tests, and the free Render Postgres's internal URL in Render's settings. A free Render database expires 30 days after it's created.
- Every row is keyed by `user_id`, and every read and write takes one. IDs match `^[a-z0-9-]{3,40}$` and come from the client, since there's no login. There is no global memory.
- Writes go only through the write gate, `memory_gate.run_gate`. The extraction call sees only the user's message and their current memory. A write passes only if its key is allowlisted (`answer_style`, `role`, `office`), its evidence is quoted from the user's own message, and its value is one line of at most 80 characters with no URL, email address, question or `<>{}`. Neither the value nor the evidence may read like an instruction. At most 3 writes per turn.
- The gate runs after every good answer, refusals included. A failed answer writes nothing, and so does a failed extraction. If the store is down, `/ask` answers without memory and says so: memory never causes a 500.
- Stored facts shape tone, format and emphasis only, inside `<user_memory>` near the top of the system prompt. Policy answers still come only from retrieved chunks, with citations.
- No chat history goes to the model. Recall in a new session comes from the store.
- The gate logs one JSON line per decision: IDs, key, verdict and reason. Never the message, a value, the evidence or a raw error.
- Forgetting is `DELETE /memory` (one key, or all of a user's facts) plus replace-on-write. There's no automatic decay yet.
- Store tests run only against local Postgres and skip otherwise. Gate and API tests use fakes.