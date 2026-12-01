"""Week 1 live demo — five stages in one file, built up live in class.

Week 2 grounds /ask in ingested documents (RAG) and adds /ingest, /debug/retrieve and /health;
chunking, embeddings, Pinecone and the grounding prompt live in rag.py.

Week 3 adds POST /agent: a Google ADK agent (northwind_agent/) that searches with the same
retrieval, deciding for itself what to search for and when it has enough to answer.

Week 4 gives /ask durable memory per user. With a user_id, the user's stored facts shape the
answer's tone and format, and after the answer a write gate decides what to remember
(memory_store.py, memory_gate.py). GET and DELETE /memory show and forget facts, and /health
reports the store. Without a user_id, /ask works exactly as before.
"""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from google.genai import errors as genai_errors
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

import memory_gate
import memory_store
import rag
from northwind_agent.runner import run_agent

# Load .env from this folder so the key is found regardless of shell working directory.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH)


def error_kind(exc: Exception) -> str:
    """What to log about a failure: StoreUnavailable already names only the kind; else the type."""

    return str(exc) if isinstance(exc, memory_store.StoreUnavailable) else type(exc).__name__


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Week 4 — create the memory table at startup, best effort. If Postgres is down or unset,
    log it and start anyway: the next store call that gets through creates the table."""

    try:
        await run_in_threadpool(memory_store.ensure_schema)  # blocking I/O, off the event loop
    except Exception as exc:  # pylint: disable=broad-exception-caught
        memory_gate.log_event("memory_store_startup", status="down", error=error_kind(exc))
    yield


# Reuse one client so TLS handshakes are not repeated on every request.
app = FastAPI(lifespan=lifespan)
client = OpenAI()  # Reads OPENAI_API_KEY from the environment; never hardcode keys.

# Stage 4 default — cheap model so a public URL can't run up the bill; swap at request time.
DEFAULT_MODEL = "gpt-4o-mini"

# Week 4 — the write gate's extraction call: the same client and the default model, so changing
# DEFAULT_MODEL moves both calls. 15 s timeout, at most 1 retry. Tests swap in a fake.
memory_extractor = memory_gate.openai_extractor(client, DEFAULT_MODEL)

# Stage 5 — per-1K-token input/output USD (derived from OpenAI list prices).
# Doubles as the allowlist: /ask rejects any model that is not priced here.
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
}

# Week 2 — input limits shared by /ask, /ingest and /debug/retrieve.
MAX_QUESTION_CHARS = 1000
MAX_INGEST_CHARS = 100_000
SLUG_PATTERN = r"^[a-z0-9_-]+$"  # no "#": it separates the document_id from the chunk number


class Answer(BaseModel):
    """Structured model output — this is what turns a chatbot into a component."""

    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources_needed: bool
    # Week 2 — grounding: the chunks the answer came from, or a refusal.
    citations: list[str]
    refused: bool


class AskRequest(BaseModel):
    """Typed request body so bad input is rejected before we spend tokens."""

    question: str = Field(max_length=MAX_QUESTION_CHARS)  # Week 2 — capped
    force_bad: bool = False  # Stage 3 demo knob — first attempt breaks schema on purpose.
    model: str | None = None  # Stage 4 — optional override to swap models live.
    # Week 2 — retrieval knobs: how many chunks to fetch, optionally from one document only.
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: str | None = Field(default=None, pattern=SLUG_PATTERN, max_length=100)
    # Week 4 — memory. Both IDs come from the client (there's no login). Without a user_id no
    # memory is read or written; a missing session_id is made by the server and returned.
    user_id: str | None = Field(default=None, pattern=memory_store.ID_PATTERN)
    session_id: str | None = Field(default=None, pattern=memory_store.ID_PATTERN)


class RetrievedRef(BaseModel):
    """One chunk the model was shown, best match first."""

    chunk_id: str
    document_id: str
    score: float


class UsedFact(BaseModel):
    """A stored fact that went into this answer's prompt."""

    key: str
    value: str


class MemoryWrite(BaseModel):
    """One write the extraction call proposed, and what the gate decided about it."""

    key: str
    value: str
    decision: str  # "accepted" or "rejected"
    reason: str
    saved: bool


class MemoryReport(BaseModel):
    """Week 4 — what memory did on this turn: facts used, writes decided, the store's status."""

    user_id: str
    session_id: str  # the server makes one when the request has none
    store: str  # "ok", or "down" when the read failed, and then the answer used no memory
    used: list[UsedFact]
    extraction: str  # "ok", "failed", or "skipped" when the store is down
    writes: list[MemoryWrite]
    note: str | None = None  # what went wrong, in plain words, when something did


class AskResponse(BaseModel):
    """Typed response so callers always get the same shape back."""

    answer: Answer
    tokens_used: int  # Week 2 — every model call in the request, failed attempts included
    model: str
    latency_ms: int
    cost_usd: float  # Week 2 — those same model calls plus the question's embedding
    # Week 2 — what the model was shown, and the question's embedding tokens.
    retrieved: list[RetrievedRef]
    embedding_tokens: int
    # Week 4 — only with a user_id; its extraction call counts in tokens_used and cost_usd.
    memory: MemoryReport | None = None


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Turn real usage into dollars — same prompt, different model, different cost."""

    prices = MODEL_PRICES_PER_1K.get(model, MODEL_PRICES_PER_1K[DEFAULT_MODEL])
    input_per_1k, output_per_1k = prices
    return (prompt_tokens / 1000 * input_per_1k) + (completion_tokens / 1000 * output_per_1k)


@dataclass
class Usage:
    """Week 2 — tokens across every model call in one request, failed attempts included."""

    total: int = 0
    prompt: int = 0
    completion: int = 0

    def add(self, billed: dict | None) -> None:
        """Add the `usage` object of one call's JSON response."""

        billed = billed or {}
        self.total += billed.get("total_tokens", 0)
        self.prompt += billed.get("prompt_tokens", 0)
        self.completion += billed.get("completion_tokens", 0)


def call_model_structured(messages: rag.Messages, model: str, usage: Usage) -> Answer:
    """
    Stage 2 center: OpenAI structured output forces exactly the Answer schema.
    Returns the parsed answer and adds the call's token counts from billing metadata to usage.
    Week 2: takes grounding messages (rules, chunks, question) rather than a bare question.
    """

    response = client.chat.completions.with_raw_response.parse(
        model=model,
        messages=messages,
        response_format=Answer,
    )
    # The call is billed whatever happens next, and parse() validates as it goes: count it first.
    usage.add(response.http_response.json().get("usage"))

    parsed = response.parse().choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")
    return parsed


def call_model_unsafe(messages: rag.Messages, model: str, usage: Usage) -> Answer:
    """
    Stage 3 demo path: free-form JSON call, then validate locally.
    The bad instruction makes confidence a string so Pydantic rejects it reliably.
    """

    response = client.chat.completions.with_raw_response.create(
        model=model,
        messages=[
            *messages,
            {
                "role": "user",
                "content": (
                    "Reply with ONLY a JSON object using keys answer, confidence, sources_needed, "
                    "citations, refused. Set confidence to the string 'very high' (not a number)."
                ),
            },
        ],
    )

    # Count the call first: this path exists to fail the validation below.
    usage.add(response.http_response.json().get("usage"))

    raw = response.parse().choices[0].message.content or ""
    # Guardrail: refuse malformed output instead of passing it through to clients.
    return Answer.model_validate_json(raw)


def enforce_grounding(answer: Answer, retrieved_ids: set[str]) -> Answer:
    """
    Week 2 — the code owns the refusal format: any refusal comes back in one exact shape, whatever
    the model wrote. A real answer must cite at least one chunk, all of them retrieved; if not,
    check_citations raises ValueError and the answer gets the same one retry as a schema failure.
    """

    if answer.refused or answer.answer == rag.REFUSAL_TEXT:
        return answer.model_copy(
            update={"answer": rag.REFUSAL_TEXT, "citations": [], "refused": True}
        )
    rag.check_citations(answer.citations, retrieved_ids)
    return answer


# Week 4 — memory around one /ask turn: read before the answer, gate after it.
STORE_DOWN_NOTE = (
    "The memory store is unavailable: answered without memory, and nothing was remembered."
)
EXTRACTION_FAILED_NOTE = "Memory extraction failed: nothing new was remembered this turn."
WRITE_VALUE_CHARS = 120  # a rejected value can be anything: show only its start, on one line


@dataclass
class MemoryTurn:
    """One turn's memory: who asked, in which session, and what the store returned."""

    user_id: str
    session_id: str
    store_ok: bool
    facts: list[memory_store.Fact]

    def prompt_facts(self) -> list[tuple[str, str]]:
        """The (key, value) pairs that go into the answer's system prompt."""

        return [(fact.key, fact.value) for fact in self.facts]


def new_session_id() -> str:
    """A fresh session ID that matches memory_store.ID_PATTERN."""

    return f"s-{uuid.uuid4().hex[:12]}"


def start_memory(body: AskRequest) -> MemoryTurn | None:
    """Read the user's facts before the answer: None without a user_id. If the store is down,
    an empty turn with store_ok=False, never an error for the caller."""

    if body.user_id is None:
        return None
    session_id = body.session_id or new_session_id()
    try:
        facts = memory_store.get_memory(body.user_id)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        memory_gate.log_event(
            "memory_read_failed",
            user_id=body.user_id,
            session_id=session_id,
            error=error_kind(exc),
        )
        return MemoryTurn(body.user_id, session_id, store_ok=False, facts=[])
    return MemoryTurn(body.user_id, session_id, store_ok=True, facts=facts)


def gate_turn(turn: MemoryTurn, question: str, extraction: Usage) -> tuple[str, list[MemoryWrite]]:
    """Run the write gate on the user's message, adding the extraction call's usage. Returns the
    extraction status ("ok" or "failed") and every write decision. Never raises."""

    try:
        result = memory_gate.run_gate(
            turn.user_id, turn.session_id, question, dict(turn.prompt_facts()), memory_extractor
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught  # run_gate shouldn't raise
        memory_gate.log_event(
            "memory_gate_error",
            user_id=turn.user_id,
            session_id=turn.session_id,
            error=error_kind(exc),
        )
        return "failed", []
    extraction.add(result.usage)
    writes = [
        MemoryWrite(
            key=memory_gate.safe_key(decision.write.key),
            value=" ".join(decision.write.value.split())[:WRITE_VALUE_CHARS],
            decision="accepted" if decision.accepted else "rejected",
            reason=decision.reason,
            saved=decision.saved,
        )
        for decision in result.decisions
    ]
    return ("ok" if result.status == "ok" else "failed"), writes


def finish_memory(turn: MemoryTurn | None, question: str) -> tuple[MemoryReport | None, Usage]:
    """After a good answer (a refusal counts): run the gate and report what memory did. Returns
    the report (None without a user_id) and the extraction call's usage."""

    extraction = Usage()
    if turn is None:
        return None, extraction
    if turn.store_ok:
        status, writes = gate_turn(turn, question, extraction)
    else:
        status, writes = "skipped", []  # nothing could be saved, so don't pay for extraction
    notes = {"skipped": STORE_DOWN_NOTE, "failed": EXTRACTION_FAILED_NOTE}
    report = MemoryReport(
        user_id=turn.user_id,
        session_id=turn.session_id,
        store="ok" if turn.store_ok else "down",
        used=[UsedFact(key=key, value=value) for key, value in turn.prompt_facts()],
        extraction=status,
        writes=writes,
        note=notes.get(status),
    )
    return report, extraction


def extraction_cost_usd(extraction: Usage) -> float:
    """The extraction call's cost: it always runs on DEFAULT_MODEL, whatever answered."""

    return compute_cost_usd(DEFAULT_MODEL, extraction.prompt, extraction.completion)


@app.post("/ask", response_model_exclude_none=True)
def ask(body: AskRequest) -> AskResponse:
    """Answer one question from the ingested docs: retrieval, grounding, guardrails, cost.
    Week 4: with a user_id, stored facts shape the answer and a write gate runs after it."""

    model = body.model or DEFAULT_MODEL
    # Wallet guard: reject unpriced models before any tokens are spent.
    if model not in MODEL_PRICES_PER_1K:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported model '{model}'. Allowed: {', '.join(MODEL_PRICES_PER_1K)}",
        )
    # Week 2 — a blank question has nothing to embed.
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question is empty or whitespace-only")

    # Week 2 — one timer for the whole request: embed, retrieve, generate, retries included.
    start = time.perf_counter()
    turn = start_memory(body)  # Week 4 — read before the answer; None without a user_id
    matches, embedding_tokens = rag.retrieve(
        body.question, top_k=body.top_k, document_id=body.document_id
    )
    embedding_cost = rag.embedding_cost_usd(embedding_tokens)
    retrieved = [
        RetrievedRef(chunk_id=m.chunk_id, document_id=m.document_id, score=round(m.score, 4))
        for m in matches
    ]

    # Nothing to ground on (empty namespace, or no such document): refuse without the model.
    if not matches:
        memory, extraction = finish_memory(turn, body.question)
        return AskResponse(
            answer=Answer(
                answer=rag.REFUSAL_TEXT,
                confidence=0.0,
                sources_needed=True,
                citations=[],
                refused=True,
            ),
            tokens_used=extraction.total,
            model=model,
            latency_ms=int((time.perf_counter() - start) * 1000),
            cost_usd=round(embedding_cost + extraction_cost_usd(extraction), 8),
            retrieved=[],
            embedding_tokens=embedding_tokens,
            memory=memory,
        )

    messages = rag.grounding_messages(body.question, matches, turn.prompt_facts() if turn else [])
    retrieved_ids = {m.chunk_id for m in matches}
    usage = Usage()
    answer: Answer | None = None
    last_error: str | None = None

    # Stage 3: one retry keeps the logic legible while still protecting callers.
    for attempt in range(2):
        try:
            # First attempt with force_bad uses the unsafe path; retry uses structured output.
            use_bad_path = body.force_bad and attempt == 0
            if use_bad_path:
                reply = call_model_unsafe(messages, model, usage)
            else:
                reply = call_model_structured(messages, model, usage)

            answer = enforce_grounding(reply, retrieved_ids)
            break
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)

    # Clean failure — never leak a half-parsed response to the client. Nothing is remembered.
    if answer is None:
        raise HTTPException(
            status_code=502,
            detail=f"Model response failed validation after retry: {last_error}",
        )

    # Week 4 — the write gate runs only after a good answer, outside the retry's except clause.
    memory, extraction = finish_memory(turn, body.question)
    latency_ms = int((time.perf_counter() - start) * 1000)
    cost_usd = (
        compute_cost_usd(model, usage.prompt, usage.completion)
        + embedding_cost
        + extraction_cost_usd(extraction)
    )
    return AskResponse(
        answer=answer,
        tokens_used=usage.total + extraction.total,
        model=model,
        latency_ms=latency_ms,
        cost_usd=round(cost_usd, 8),
        retrieved=retrieved,
        embedding_tokens=embedding_tokens,
        memory=memory,
    )


# Week 2 — ingest: plain text in; chunked, embedded and upserted to Pinecone (see rag.py).
class IngestRequest(BaseModel):
    """One document per call; sending the same document_id again replaces it."""

    text: str = Field(max_length=MAX_INGEST_CHARS)
    document_id: str = Field(pattern=SLUG_PATTERN, max_length=100)  # becomes the chunk ID prefix
    source: str | None = Field(default=None, max_length=200)


class IngestResponse(BaseModel):
    """What was written, including the chunk IDs that /ask will cite."""

    document_id: str
    chunks_indexed: int
    status: str  # "created" or "replaced"
    chunk_ids: list[str]
    embedding_tokens: int
    cost_usd: float


@app.post("/ingest")
def ingest(body: IngestRequest) -> IngestResponse:
    """Chunk, embed and upsert one document, replacing any earlier version of it."""

    chunks = rag.chunk_text(body.text)
    # Malformed fields are FastAPI's 422; well-formed text with nothing to index is a 400.
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="text is empty or whitespace-only: nothing to index",
        )

    chunk_ids, replaced, embedding_tokens = rag.upsert_document(
        body.document_id,
        chunks,
        # Pinecone metadata can't hold null, so a missing source falls back to the document_id.
        source=body.source or body.document_id,
    )
    return IngestResponse(
        document_id=body.document_id,
        chunks_indexed=len(chunk_ids),
        status="replaced" if replaced else "created",
        chunk_ids=chunk_ids,
        embedding_tokens=embedding_tokens,
        # 8 decimals, not Week 1's 6: a short embedding costs less than $0.000001.
        cost_usd=round(rag.embedding_cost_usd(embedding_tokens), 8),
    )


# Week 2 — retrieval only, no LLM: prove the right chunks come back before /ask relies on them.
PREVIEW_CHARS = 300


class RetrievedChunk(BaseModel):
    """One match, with enough text to judge whether it is the right chunk."""

    chunk_id: str
    document_id: str
    source: str
    score: float  # cosine similarity: higher means closer
    preview: str


class RetrieveResponse(BaseModel):
    """Top-k matches, best first, plus what embedding the question cost."""

    matches: list[RetrievedChunk]
    embedding_tokens: int
    cost_usd: float


def text_preview(text: str) -> str:
    """The start of a chunk on one line, so a list of matches reads at a glance."""

    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS].rstrip() + "..."


@app.get("/debug/retrieve")
def debug_retrieve(
    q: Annotated[str, Query(max_length=MAX_QUESTION_CHARS)],
    k: Annotated[int, Query(ge=1, le=10)] = 5,
    document_id: Annotated[str | None, Query(pattern=SLUG_PATTERN, max_length=100)] = None,
) -> RetrieveResponse:
    """Question in, top-k chunks and scores out: the retrieval half of /ask, testable on its own."""

    if not q.strip():
        raise HTTPException(status_code=400, detail="q is empty or whitespace-only")
    matches, embedding_tokens = rag.retrieve(q, top_k=k, document_id=document_id)
    return RetrieveResponse(
        matches=[
            RetrievedChunk(
                chunk_id=match.chunk_id,
                document_id=match.document_id,
                source=match.source,
                score=round(match.score, 4),
                preview=text_preview(match.text),
            )
            for match in matches
        ],
        embedding_tokens=embedding_tokens,
        cost_usd=round(rag.embedding_cost_usd(embedding_tokens), 8),
    )


class HealthResponse(BaseModel):
    """Whether Pinecone answered, how many vectors this service's namespace holds, and (Week 4)
    whether the memory store answered."""

    status: str  # "ok" or "error"
    index: str
    namespace: str
    vector_count: int | None = None
    error: str | None = None
    memory_store: str  # Week 4 — "ok" or "down"; it never changes the status code


def memory_store_status() -> str:
    """Week 4 — "ok" if Postgres answers a quick SELECT 1, else "down" (logged, never raised)."""

    try:
        memory_store.ping()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        memory_gate.log_event("memory_store_down", error=error_kind(exc))
        return "down"
    return "ok"


@app.get("/health", response_model_exclude_none=True)
def health(response: Response) -> HealthResponse:
    """A real Pinecone round trip, so a missing key or index shows up here first, as a 503.
    Week 4: the memory store's status goes in the body only, so a database blip doesn't mark
    the whole service unhealthy."""

    memory = memory_store_status()
    try:
        count = rag.namespace_vector_count()
    # Any failure means "not ready": report its kind, never its details.
    except Exception as exc:  # pylint: disable=broad-exception-caught
        response.status_code = 503
        reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        return HealthResponse(
            status="error",
            index=rag.INDEX_NAME,
            namespace=rag.NAMESPACE,
            error=reason,
            memory_store=memory,
        )
    return HealthResponse(
        status="ok",
        index=rag.INDEX_NAME,
        namespace=rag.NAMESPACE,
        vector_count=count,
        memory_store=memory,
    )


# Week 4 — the memory store over HTTP: what is stored for one user, and forgetting it.
MEMORY_DOWN_DETAIL = "memory store is unavailable"
UserIdQuery = Annotated[str, Query(pattern=memory_store.ID_PATTERN)]
KeyQuery = Annotated[str | None, Query(pattern=memory_store.KEY_PATTERN)]


class StoredFact(BaseModel):
    """One stored fact, with where it came from and when it was last written."""

    key: str
    value: str
    source: str
    session_id: str
    reason: str
    updated_at: datetime


class MemoryListResponse(BaseModel):
    """Every fact stored for one user, sorted by key."""

    user_id: str
    facts: list[StoredFact]


class ForgetResponse(BaseModel):
    """How many facts a DELETE removed: one key's, or all of the user's when key is null."""

    user_id: str
    key: str | None
    forgotten: int


@app.get("/memory")
def read_memory(user_id: UserIdQuery) -> MemoryListResponse:
    """Every fact stored for one user, with its source, session and last update."""

    try:
        facts = memory_store.get_memory(user_id)
    except memory_store.StoreUnavailable as exc:
        memory_gate.log_event("memory_read_failed", user_id=user_id, error=error_kind(exc))
        raise HTTPException(status_code=503, detail=MEMORY_DOWN_DETAIL) from None
    return MemoryListResponse(
        user_id=user_id,
        facts=[StoredFact.model_validate(fact, from_attributes=True) for fact in facts],
    )


@app.delete("/memory")
def forget_memory(user_id: UserIdQuery, key: KeyQuery = None) -> ForgetResponse:
    """Forget one key, or every fact of the user when no key is given."""

    try:
        forgotten = memory_store.forget(user_id, key)
    except memory_store.StoreUnavailable as exc:
        memory_gate.log_event("memory_forget_failed", user_id=user_id, error=error_kind(exc))
        raise HTTPException(status_code=503, detail=MEMORY_DOWN_DETAIL) from None
    return ForgetResponse(user_id=user_id, key=key, forgotten=forgotten)


# Week 3 — the agent: the same retrieval, but the model decides what to search and when to stop.
class AgentRequest(BaseModel):
    """One task for the agent, capped like a question to /ask."""

    task: str = Field(max_length=MAX_QUESTION_CHARS)


class AgentResponse(BaseModel):
    """The checked answer, the Think / Act / Observe steps behind it, and what the run cost."""

    answer: str
    refused: bool
    citations: list[str]
    steps: list[dict[str, Any]]  # numbered think / act / observe / answer steps, in order
    model_calls: int
    tool_calls: int
    tokens: dict[str, int]  # input, thinking, output and total, over the run's model calls
    embedding_tokens: int
    latency_ms: int
    stop_reason: str  # final_answer, citation_check_failed, step_limit or timeout
    model: str


@app.post("/agent")
def agent(body: AgentRequest) -> AgentResponse:
    """
    Run the agent on one task: at most 8 model calls, 4 searches and 60 seconds, and an answer
    must cite chunks its own searches returned, or the refusal replaces it. A plain `def`, so
    FastAPI runs it in a worker thread, where run_agent can start its own event loop.
    """

    if not body.task.strip():
        raise HTTPException(status_code=400, detail="task is empty or whitespace-only")
    try:
        run = run_agent(body.task.strip())
    # Gemini refused the call: pass a 429 through, so the caller knows to wait and retry.
    except genai_errors.APIError as exc:
        raise HTTPException(
            status_code=429 if exc.code == 429 else 502,
            detail=f"Gemini API error {exc.code} {exc.status}: {exc.message}",
        ) from exc
    # Only the fields above: the run's raw ADK events stay in run logs, out of the response.
    return AgentResponse.model_validate(run)
