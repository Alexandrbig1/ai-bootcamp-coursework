#!/usr/bin/env python3
"""Run the Week 3 agent on one task from the terminal: its Think / Act / Observe steps, the answer
and what the run cost. Each run is saved to runs/ (git-ignored: it quotes Northwind text).

Run (from this folder):
  .venv/bin/python run_agent.py "How many remote days are allowed?"
  .venv/bin/python run_agent.py --max-llm-calls 1 "..."   # force the cap, to see the fixed reply
"""

import argparse
import json
import re
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from google.genai import errors

from northwind_agent.runner import MAX_LLM_CALLS, run_agent

RUNS_DIR = Path(__file__).resolve().parent / "runs"
WIDTH = 100
STOPS = {
    "final_answer": "the model answered, and the citation check passed",
    "citation_check_failed": "the answer failed the citation check, so the refusal replaced it",
    "step_limit": "the run reached its cap of {cap} model call(s): fixed reply",
    "timeout": "the run reached its time limit: fixed reply",
}


def call_text(call: dict) -> str:
    """search_docs(query='...', document_id=None) style."""

    args = ", ".join(f"{name}={value!r}" for name, value in call["args"].items())
    return f"{call['tool']}({args})"


def describe(step: dict) -> list[str]:
    """The lines one step prints, before wrapping."""

    kind = step["kind"]
    if kind == "think":
        lines = [step["thought"] or "(no thought summary)"]
        if step["text"]:
            lines.append(f"said: {step['text']}")
        return lines + [f"-> {call_text(call)}" for call in step["calls"]]
    if kind == "act":
        cut_off = "" if step.get("finished", True) else "  (stopped before it returned)"
        return [call_text(step) + cut_off]
    if kind == "observe":
        if step["status"] != "ok":
            return [f"{step['status']}: {step['message']}"]
        hits = ", ".join(f"{hit['chunk_id']} {hit['score']:.3f}" for hit in step["results"])
        lines = [f"ok: {hits or 'no matches'}"]
        return lines + ([f'"{step["preview"]}"'] if step["preview"] else [])
    lines = [step["text"] or "(no text)"]
    if step.get("error"):
        lines.append(f"model error: {step['error']}")
    if step.get("check"):
        lines.append(f"check: {step['check']}")
    return lines


def print_step(step: dict) -> None:
    """One numbered step: its label in a fixed-width column, each paragraph wrapped under it."""

    label = f"{step['n']:>2}. {step['kind'].upper():<8} "
    indent = " " * len(label)
    paragraphs = [p for line in describe(step) for p in line.splitlines() if p.strip()]
    for i, paragraph in enumerate(paragraphs or [""]):
        for j, piece in enumerate(textwrap.wrap(paragraph, WIDTH - len(label)) or [""]):
            print((label if i == j == 0 else indent) + piece)


def save(run: dict) -> Path:
    """Write the whole run, raw ADK events included, to runs/<UTC time>-<first words>.json."""

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = "-".join(re.findall(r"[a-z0-9]+", run["task"].lower())[:6]) or "task"
    path = RUNS_DIR / f"{stamp}-{slug}.json"
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> int:
    """Run one task, print the trace and the result, save the run."""

    parser = argparse.ArgumentParser(description="Run the Week 3 agent on one task.")
    parser.add_argument("task", help="the question, in quotes")
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=MAX_LLM_CALLS,
        help=f"model-call cap for this run (default {MAX_LLM_CALLS})",
    )
    args = parser.parse_args()
    task = args.task.strip()
    if not task:
        parser.error("the task is empty")
    if args.max_llm_calls < 1:  # ADK reads 0 or less as "no cap at all"
        parser.error("--max-llm-calls must be at least 1")

    print(f"Task: {task}\n")
    try:
        run = run_agent(task, max_llm_calls=args.max_llm_calls)
    except errors.APIError as exc:  # the API's own message: a 429 says how long to wait
        print(f"Gemini API error: HTTP {exc.code} {exc.status}: {exc.message}")
        return 1
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"Run failed: {type(exc).__name__}")  # the kind only: details can hold a URL
        return 1

    for step in run["steps"]:
        print_step(step)
    stop = run["stop_reason"]
    print(f"\nStop: {stop} ({STOPS.get(stop, stop).format(cap=args.max_llm_calls)})")
    print(f"Answer: {run['answer']}")
    print(f"Citations: {', '.join(run['citations']) or '(none)'}")
    tokens = run["tokens"]
    print(
        f"Model calls {run['model_calls']} · tool calls {run['tool_calls']} · "
        f"tokens {tokens['total']:,} (input {tokens['input']:,}, thinking {tokens['thinking']:,}, "
        f"output {tokens['output']:,}) · embedding tokens {run['embedding_tokens']} · "
        f"{run['latency_ms']:,} ms · model {run['model']}"
    )
    print(f"Saved {save(run).relative_to(RUNS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
