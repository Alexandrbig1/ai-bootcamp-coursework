"""Week 3 agent demo page: give the agent a task, then watch it think, search and answer.

Run (from this folder), with the API running in another terminal:
  .venv/bin/uvicorn main:app --port 8000
  .venv/bin/streamlit run agent_page.py

The page calls only POST /agent (and GET /health) on the API URL in the sidebar. It never talks
to Gemini, OpenAI or Pinecone directly, and it holds no keys.
"""

import httpx
import streamlit as st

# The same local/live label as the Week 2 page and the ingest script.
from ingest_folder import target_label

DEFAULT_API_URL = "http://127.0.0.1:8000"
TIMEOUT = 120.0  # the agent stops itself at 60 s; the rest is headroom for the API around it
MAX_TASK_CHARS = 1000  # the API's limit
EXAMPLES = {
    "Two-part question": (
        "I lost my laptop on a business trip of about 80 miles. "
        "How fast must I report it, and what mileage rate can I claim?"
    ),
    "One-part question": "How many remote days are allowed?",
    "Partly covered": "What is the WB-9 payload limit, and how much does it cost?",
    "Not in the docs": "What is the parental leave policy?",
}
STEP_COLORS = {"think": "blue", "act": "orange", "observe": "green", "answer": "violet"}
REFUSAL_NOTES = {
    "final_answer": "The documents don't cover this, so the agent refused.",
    "citation_check_failed": (
        "The model's answer failed the citation check, so the refusal replaced it. "
        "Its own text is in the last step."
    ),
    "step_limit": "The run hit its cap of model calls, so it returned the fixed reply.",
    "timeout": "The run hit its 60-second limit, so it returned the fixed reply.",
}
SCORE_COLUMN = st.column_config.ProgressColumn(
    "score", min_value=0.0, max_value=1.0, format="%.3f"
)


def call_api(base_url: str, method: str, path: str, **kwargs) -> tuple[int, dict]:
    """One API call; returns (HTTP status, JSON body), with status 0 if the API is unreachable."""

    try:
        response = httpx.request(method, f"{base_url}{path}", timeout=TIMEOUT, **kwargs)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:  # the kind only: messages hold the URL
        return 0, {"detail": f"Could not reach the {target_label(base_url)} API "
                             f"({type(exc).__name__})"}
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"detail": "the API sent a response that isn't JSON"}


def show_error(status: int, data: dict) -> None:
    """The API's own message: 400 and 422 explain bad input, 429 and 502 a Gemini problem."""

    detail = data.get("detail") or data.get("error")
    if isinstance(detail, list):  # FastAPI validation errors: one entry per bad field
        detail = "; ".join(f"{error['loc'][-1]}: {error['msg']}" for error in detail)
    st.error(f"HTTP {status}: {detail}" if status else detail)


def md(text: str) -> str:
    """Model text, ready for st.markdown, where a $ would otherwise start a LaTeX formula."""

    return text.replace("$", r"\$")


def call_text(call: dict) -> str:
    """search_docs(query='...', document_id='...') style."""

    args = ", ".join(f"{name}={value!r}" for name, value in call["args"].items())
    return f"{call['tool']}({args})"


def render_step(step: dict) -> None:
    """One numbered step in a bordered box: a colored label, then what happened."""

    kind = step["kind"]
    failed = kind == "observe" and step["status"] != "ok"
    with st.container(border=True):
        st.badge(f"{step['n']} · {kind.upper()}", color="red" if failed else STEP_COLORS[kind])
        if kind == "think":
            if step["thought"]:
                with st.container(height=160, border=False):  # thought summaries run long
                    st.markdown(md(step["thought"]))
            else:
                st.caption("No thought summary returned.")
            if step["text"]:
                st.markdown(md(step["text"]))
            for call in step["calls"]:
                st.code(f"→ {call_text(call)}", language=None)
        elif kind == "act":
            note = "" if step.get("finished", True) else "  # stopped before it returned"
            st.code(call_text(step) + note, language="python")
        elif kind == "observe":
            if failed:
                st.error(f"{step['status']}: {step['message']}")
            else:
                st.dataframe(
                    [{"rank": rank, **hit} for rank, hit in enumerate(step["results"], 1)],
                    column_order=["rank", "chunk_id", "score"],
                    column_config={"score": SCORE_COLUMN},
                    hide_index=True,
                )
                if step["preview"]:
                    st.caption(f"Top result: {step['preview']}")
        else:
            st.markdown(md(step["text"]) if step["text"] else "_No text._")
            if step.get("error"):
                st.error(f"Model error: {step['error']}")
            if step.get("check") == "passed":
                st.caption("Citation check: passed")
            elif step.get("check"):
                st.warning(f"Citation check: {step['check']}")


def show_run(data: dict) -> None:
    """The numbered steps, then the checked answer, its citations and what the run cost."""

    st.subheader("Steps")
    if not data["steps"]:
        st.info("No steps: the run stopped before the model replied.")
    for step in data["steps"]:
        render_step(step)

    st.subheader("Answer")
    if data["refused"]:
        note = REFUSAL_NOTES.get(data["stop_reason"], data["stop_reason"])
        st.warning(f"**Refused.** {note}\n\n{md(data['answer'])}")
    else:
        st.success(md(data["answer"]))
    citations = " ".join(f"`{chunk_id}`" for chunk_id in data["citations"]) or "none"
    st.markdown(f"**Citations:** {citations}")

    tokens = data["tokens"]
    calls_col, tools_col, tokens_col, embedding_col, latency_col = st.columns(5)
    calls_col.metric("model calls", data["model_calls"])
    tools_col.metric("tool calls", data["tool_calls"])
    tokens_col.metric("tokens", f"{tokens['total']:,}")
    embedding_col.metric("embedding tokens", data["embedding_tokens"])
    latency_col.metric("latency", f"{data['latency_ms']:,} ms")
    st.caption(
        f"stop: {data['stop_reason']} · model {data['model']} · tokens: input "
        f"{tokens['input']:,}, thinking {tokens['thinking']:,}, output {tokens['output']:,}"
    )
    with st.expander("Raw JSON response"):
        st.json(data)


def use_example(task: str) -> None:
    """Example button callback: put that task in the box."""

    st.session_state["task"] = task


st.set_page_config(page_title="Week 3 Agent Demo", layout="wide")
st.title("Week 3 — An agent over your documents")
st.caption(
    "The agent decides what to search for, reads what comes back, then searches again or "
    "answers with citations. Every step below comes from the run itself, via POST /agent."
)

with st.sidebar:
    api_url = st.text_input("API URL", DEFAULT_API_URL, key="api_url").strip().rstrip("/")
    target = target_label(api_url)
    st.markdown(f"**API target:** :{'green' if target == 'live' else 'blue'}[{target}]")
    if st.button("Check health", key="health_check"):
        health_status, health = call_api(api_url, "GET", "/health")
        if health_status == 200:
            st.success(
                f"{health['vector_count']} vectors in {health['index']} / {health['namespace']}"
            )
        else:
            show_error(health_status, health)
    st.markdown(
        "**Bounds, enforced in code**\n"
        "- 8 model calls and 60 seconds per run\n"
        "- 4 searches per run\n"
        "- an answer must cite chunks this run retrieved"
    )

st.session_state.setdefault("task", EXAMPLES["Two-part question"])
st.markdown("**Example tasks**")
for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(
        label, key=f"example_{label}", on_click=use_example, args=(example,), width="stretch"
    )
task = st.text_area("Task", key="task", max_chars=MAX_TASK_CHARS, height=100)
if st.button("Run the agent", type="primary", key="run_agent"):
    if not task.strip():
        st.warning("Type a task, or pick an example.")
    else:
        with st.spinner("The agent is thinking, searching and checking its citations..."):
            st.session_state["agent_result"] = call_api(
                api_url, "POST", "/agent", json={"task": task.strip()}
            )

if "agent_result" in st.session_state:
    result_status, result = st.session_state["agent_result"]
    if result_status == 200:
        show_run(result)
    else:
        show_error(result_status, result)
