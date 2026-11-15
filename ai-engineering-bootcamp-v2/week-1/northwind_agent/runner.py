"""run_agent(task): one bounded run of the agent, traced as Think / Act / Observe steps.

Every entry point goes through here: run_agent.py (CLI) and POST /agent in main.py, which the
Streamlit page calls. The steps are built from the events ADK yields during the run:
  think    a model response: its thought summary, if it returned one, and the tool calls it chose
  act      one tool call running, with its arguments
  observe  what the tool returned: status, chunk IDs and scores, a short preview
  answer   the model's final text, and whether it passed the citation check

Bounds and policy, all in code: at most MAX_LLM_CALLS model calls and TIMEOUT_S seconds per run
(either one ends the run with the fixed reply, never a partial guess), and after every run, the
citation check (an answer that fails it is replaced by the refusal).
"""

import asyncio
import logging
import re
import time
from contextlib import aclosing
from typing import Any

from google.adk.agents import RunConfig
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import rag

from .agent import MODEL, root_agent
from .tools import start_ledger

APP_NAME = "northwind_agent"  # the package folder's name, which is what ADK expects
USER_ID = "employee"
MAX_LLM_CALLS = 8  # ADK refuses to send model request number 9 in one run
TIMEOUT_S = 60.0  # the whole run: model calls, searches and all
FIXED_REPLY = rag.REFUSAL_TEXT  # what a run that hits a bound returns: one refusal format
PREVIEW_CHARS = 160

# A citation is a chunk ID in square brackets; one pair of brackets may hold several IDs.
_CHUNK_ID = r"[a-z0-9_-]+#\d+"
_CITATION = re.compile(rf"\[\s*({_CHUNK_ID}(?:\s*[,;]\s*{_CHUNK_ID})*)\s*\]")
_LABEL_TAG = re.compile(r"</?retrieved_content>")


class _CapStopFilter(logging.Filter):
    """Drop ADK's traceback logs for a run that hit its model-call cap: here that's a planned stop.

    Any other error still logs in full.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        error = record.exc_info[1] if record.exc_info else None
        for _ in range(10):  # walk the cause chain: ADK wraps the cap error in its own errors
            if error is None:
                return True
            if isinstance(error, LlmCallsLimitExceededError):
                return False
            error = error.__cause__ or error.__context__
        return True


for _name in ("google_adk.google.adk.workflow._node_runner", "google_adk.google.adk.runners"):
    logging.getLogger(_name).addFilter(_CapStopFilter())


def run_agent(
    task: str, max_llm_calls: int = MAX_LLM_CALLS, timeout_s: float = TIMEOUT_S
) -> dict[str, Any]:
    """Run the agent on one task from synchronous code: the CLI, or a plain `def` FastAPI route."""

    return asyncio.run(run_agent_async(task, max_llm_calls, timeout_s))


async def run_agent_async(
    task: str, max_llm_calls: int = MAX_LLM_CALLS, timeout_s: float = TIMEOUT_S
) -> dict[str, Any]:
    """One bounded run: collect ADK's events, apply the bounds and the policy, build the trace."""

    start = time.perf_counter()
    ledger = start_ledger()  # set in this task, so the tool calls ADK starts from here share it
    events: list[Event] = []  # filled as they arrive, so a stopped run keeps its partial trace
    stop_reason = "final_answer"
    try:
        async with asyncio.timeout(timeout_s):
            await _collect_events(task, max_llm_calls, events)
    except TimeoutError:
        stop_reason = "timeout"
    except LlmCallsLimitExceededError:
        stop_reason = "step_limit"
    # ADK also yields the cap as an error event before raising it; trust either signal.
    capped = any(event.error_code == LlmCallsLimitExceededError.__name__ for event in events)
    if stop_reason == "final_answer" and capped:
        stop_reason = "step_limit"

    steps = steps_from_events(events)
    if stop_reason == "final_answer":
        answer, citations, failure = check_answer(final_text(events), ledger.returned_ids)
        if failure:
            stop_reason = "citation_check_failed"
        _note_check(steps, failure)
    else:  # a bound was hit: the fixed reply, never a partial guess
        answer, citations = FIXED_REPLY, []

    return {
        "task": task,
        "answer": answer,
        "refused": answer == rag.REFUSAL_TEXT,
        "citations": citations,
        "steps": steps,
        "model_calls": sum(1 for event in events if _from_model(event)),
        "tool_calls": sum(len(event.get_function_responses()) for event in events),
        "tokens": token_totals(events),
        "embedding_tokens": ledger.embedding_tokens,
        "latency_ms": int((time.perf_counter() - start) * 1000),
        "stop_reason": stop_reason,
        "model": MODEL,
        # The raw ADK run log, for runs/ only: it quotes Northwind text.
        "events": [event.model_dump(mode="json", exclude_none=True) for event in events],
    }


async def _collect_events(task: str, max_llm_calls: int, events: list[Event]) -> None:
    """Run the agent once, in a fresh session, appending each event as ADK yields it."""

    sessions = InMemorySessionService()
    async with Runner(app_name=APP_NAME, agent=root_agent, session_service=sessions) as runner:
        session = await sessions.create_session(app_name=APP_NAME, user_id=USER_ID)
        message = types.Content(role="user", parts=[types.Part(text=task)])
        stream = runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=message,
            run_config=RunConfig(max_llm_calls=max_llm_calls),
        )
        async with aclosing(stream):  # closed promptly if a bound stops the run mid-stream
            async for event in stream:
                events.append(event)


def check_answer(answer: str, returned_ids: set[str]) -> tuple[str, list[str], str | None]:
    """
    The policy, run in code after every run. Returns (answer, citations, why it failed or None).

    The exact refusal passes with no citations. Any other answer must cite at least one chunk, and
    every chunk it cites must be one that search_docs returned in this run; an answer that breaks
    either rule is replaced by the refusal.
    """

    if answer.strip() == rag.REFUSAL_TEXT:
        return rag.REFUSAL_TEXT, [], None
    citations = citations_in(answer)
    try:
        rag.check_citations(citations, returned_ids)  # Week 2's rule, reused as-is
    except ValueError as exc:
        return rag.REFUSAL_TEXT, [], str(exc)
    return answer, citations, None


def _note_check(steps: list[dict[str, Any]], failure: str | None) -> None:
    """Record the check's result on the answer step, which keeps the model's raw text."""

    for step in reversed(steps):
        if step["kind"] == "answer":
            step["check"] = f"failed: {failure}" if failure else "passed"
            return


def steps_from_events(events: list[Event]) -> list[dict[str, Any]]:
    """Think / Act / Observe / Answer steps, numbered, in the order they happened."""

    steps: list[dict[str, Any]] = []
    waiting: dict[str, types.FunctionCall] = {}  # calls the model chose, until their result is in
    for event in events:
        parts = event.content.parts if event.content and event.content.parts else []
        thought = " ".join(part.text.strip() for part in parts if part.thought and part.text)
        text = "".join(part.text for part in parts if part.text and not part.thought).strip()
        calls = event.get_function_calls()
        responses = event.get_function_responses()
        if calls:
            steps.append(
                {
                    "kind": "think",
                    "thought": thought or None,
                    "text": text or None,  # anything the model said alongside its calls
                    "calls": [_call(call) for call in calls],
                }
            )
            waiting.update({call.id or call.name or "": call for call in calls})
        elif responses:
            for response in responses:
                call = waiting.pop(response.id or response.name or "", None)
                act = {"kind": "act", **_call(call)} if call else _act_without_call(response)
                steps.extend([act, _observe(response)])
        elif _from_model(event) and event.is_final_response():
            if thought:
                steps.append({"kind": "think", "thought": thought, "text": None, "calls": []})
            answer: dict[str, Any] = {"kind": "answer", "text": text}
            if event.error_code:  # e.g. the model sent a malformed tool call instead of an answer
                answer["error"] = f"{event.error_code}: {event.error_message or ''}".strip(": ")
            steps.append(answer)
    for call in waiting.values():  # a tool call that never returned (the run was stopped)
        steps.append({"kind": "act", **_call(call), "finished": False})
    return [{"n": n, **step} for n, step in enumerate(steps, 1)]


def final_text(events: list[Event]) -> str:
    """The model's last user-facing text (thought summaries left out), or "" if it gave none."""

    for event in reversed(events):
        if _from_model(event) and event.is_final_response():
            parts = event.content.parts if event.content and event.content.parts else []
            return "".join(part.text for part in parts if part.text and not part.thought).strip()
    return ""


def citations_in(text: str) -> list[str]:
    """Chunk IDs cited in square brackets, in order of first appearance, each listed once."""

    cited: list[str] = []
    for group in _CITATION.findall(text):
        for chunk_id in re.split(r"\s*[,;]\s*", group):
            if chunk_id not in cited:
                cited.append(chunk_id)
    return cited


def token_totals(events: list[Event]) -> dict[str, int]:
    """Tokens across every model call in the run, from each response's usage metadata."""

    totals = {"input": 0, "thinking": 0, "output": 0, "total": 0}
    for event in events:
        if usage := event.usage_metadata:
            totals["input"] += usage.prompt_token_count or 0
            totals["thinking"] += usage.thoughts_token_count or 0
            totals["output"] += usage.candidates_token_count or 0
            totals["total"] += usage.total_token_count or 0
    return totals


def _from_model(event: Event) -> bool:
    """
    A model response, one per model call. Not a tool result, and not one of ADK's own error
    events (such as the call cap), which carry an error_code but no model content or usage.
    """

    if event.partial:
        return False
    is_model_content = bool(event.content and event.content.role == "model")
    return is_model_content or event.usage_metadata is not None


def _call(call: types.FunctionCall) -> dict[str, Any]:
    """A tool call as tool name plus arguments."""

    return {"tool": call.name, "args": dict(call.args or {})}


def _act_without_call(response: types.FunctionResponse) -> dict[str, Any]:
    """An act step for a result whose call event was never seen; it can't name the arguments."""

    return {"kind": "act", "tool": response.name, "args": {}}


def _observe(response: types.FunctionResponse) -> dict[str, Any]:
    """What a tool returned, in short: its status, then chunk IDs and scores or its message."""

    result = response.response or {}
    status = result.get("status", "unknown")
    step: dict[str, Any] = {"kind": "observe", "tool": response.name, "status": status}
    if status == "ok":
        hits = result.get("results") or []
        step["results"] = [{"chunk_id": hit["chunk_id"], "score": hit["score"]} for hit in hits]
        step["preview"] = _preview(hits[0]["text"]) if hits else ""
    else:
        step["message"] = str(result.get("message") or result)[:PREVIEW_CHARS]
    return step


def _preview(text: str) -> str:
    """The start of a result's text on one line, without its label."""

    flat = " ".join(_LABEL_TAG.sub("", text).split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS].rstrip() + "..."
