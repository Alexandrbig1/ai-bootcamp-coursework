"""Week 4 memory demo page: chat as a user, start fresh sessions, and see what the API remembers.

Run (from this folder), with the API running locally or deployed:
  .venv/bin/uvicorn main:app --port 8000      # only for a local API, in another terminal
  .venv/bin/streamlit run memory_page.py

The API URL starts as API_BASE_URL from .env (default: local) and can be changed in the sidebar.
The page shows "local" or "live", never the URL itself, so screenshots are safe to share. It calls
only the API (POST /ask, GET and DELETE /memory): never OpenAI, Pinecone or Postgres, and it holds
no keys. Each question goes to /ask on its own with the user_id and session_id. The chat on this
page is never sent, so whatever an answer knows about the user comes from the memory store.
"""

import re
import uuid

import httpx
import streamlit as st

# The same API_BASE_URL lookup and local/live label as the other pages and the ingest script.
from ingest_folder import BASE_URL, target_label

TIMEOUT = 180.0  # a sleeping Render free instance can take a minute to wake up
ID_PATTERN = r"[a-z0-9-]{3,40}"  # the API's rule for user_id and session_id
USERS = ["demo-user", "other-user", "custom"]
SESSION_A = (
    "I'm a field engineer on the Support team and I like short answers in bullet points. "
    "How many days a week can I work remotely?"
)
SESSION_B = "How does mileage reimbursement work?"
_MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+\-.!|$~>])")


def call_api(base_url: str, method: str, path: str, **kwargs) -> tuple[int, dict]:
    """One API call; returns (HTTP status, JSON body), with status 0 if the API is unreachable."""

    try:
        response = httpx.request(method, f"{base_url}{path}", timeout=TIMEOUT, **kwargs)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:  # the kind only: messages hold the URL
        return 0, {
            "detail": f"Could not reach the {target_label(base_url)} API ({type(exc).__name__})"
        }
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"detail": "the API sent a response that isn't JSON"}


def show_error(status: int, data: dict) -> None:
    """The API's own message: 422 explains bad input, 503 a memory store that's down."""

    detail = data.get("detail") or data.get("error")
    if isinstance(detail, list):  # FastAPI validation errors: one entry per bad field
        detail = "; ".join(f"{error['loc'][-1]}: {error['msg']}" for error in detail)
    st.error(f"HTTP {status}: {detail}" if status else detail)


def md(text: str) -> str:
    """Model text, ready for st.markdown, where a $ would otherwise start a LaTeX formula."""

    return text.replace("$", r"\$")


def plain(text: str) -> str:
    """A short stored value, shown as plain text: no character keeps a markdown meaning."""

    return _MARKDOWN.sub(r"\\\1", text)


def new_session() -> None:
    """A new session_id and an empty chat. The memory store is left as it is."""

    st.session_state["session_id"] = f"ui-{uuid.uuid4().hex[:12]}"
    st.session_state["messages"] = []


def show_memory(memory: dict) -> None:
    """What memory did on this turn: the stored facts the answer used, and each proposed write."""

    with st.container(border=True):
        used = " · ".join(f"**{fact['key']}** = {plain(fact['value'])}" for fact in memory["used"])
        st.markdown(f"**Facts used:** {used or 'none'}")
        if memory["writes"]:
            st.markdown("**Write gate:**")
            for write in memory["writes"]:
                if write["saved"]:
                    verdict = ":green[accepted and saved]"
                elif write["decision"] == "accepted":
                    verdict = ":orange[accepted, not saved]"
                else:
                    verdict = ":red[rejected]"
                st.markdown(
                    f"- **{plain(write['key'])}** = {plain(write['value'])}: {verdict} "
                    f"({plain(write['reason'])})"
                )
        elif memory["extraction"] == "ok":
            st.markdown("**Write gate:** nothing new to remember")
        if memory.get("note"):
            st.warning(memory["note"])
        st.caption(
            f"session {memory['session_id']} · store {memory['store']} · "
            f"extraction {memory['extraction']}"
        )


def show_reply(reply: dict) -> None:
    """One assistant turn: the answer (or the API's error), its citations, memory and cost."""

    status, data = reply["status"], reply["data"]
    if status != 200:
        show_error(status, data)
        return
    answer = data["answer"]
    if answer["refused"]:
        st.warning(md(answer["answer"]))
    else:
        st.markdown(md(answer["answer"]))
        st.caption("Citations: " + " ".join(f"`{chunk_id}`" for chunk_id in answer["citations"]))
    if data.get("memory"):
        show_memory(data["memory"])
    cost = f"${data['cost_usd']:.6f}"
    st.caption(md(f"{data['tokens_used']:,} tokens · {cost} · {data['latency_ms']:,} ms"))


st.set_page_config(page_title="Week 4 Memory Demo", layout="wide")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", f"ui-{uuid.uuid4().hex[:12]}")

st.title("Week 4 — Memory across sessions")
st.caption(
    "Each question goes to POST /ask on its own, with your user_id and session_id. The chat below "
    "is never sent, so anything an answer knows about you comes from the memory store (sidebar)."
)
with st.expander("Demo: cross-session recall in four steps"):
    st.markdown(
        "1. As **demo-user**, ask the first question. The write gate saves your role and answer "
        "style.\n"
        "2. Restart or redeploy the API.\n"
        "3. Click **New session**, then ask the second question. It should come back as short "
        "bullets, using both facts.\n"
        "4. Switch to **other-user** and ask it again: no facts, so the default style."
    )
    st.code(SESSION_A, language=None, wrap_lines=True)
    st.code(SESSION_B, language=None)

with st.sidebar:
    api_url = st.text_input(
        "API URL",
        BASE_URL,
        type="password",
        key="api_url",
        help="Starts as API_BASE_URL from .env. Hidden, so screenshots never show it.",
    ).strip().rstrip("/")
    target = target_label(api_url)
    st.markdown(f"**API target:** :{'green' if target == 'live' else 'blue'}[{target}]")
    st.divider()
    choice = st.radio("user_id", USERS, horizontal=True, key="user_choice")
    user_id = choice
    if choice == "custom":
        user_id = st.text_input(
            "Custom user_id", key="custom_user", placeholder="3-40 of a-z, 0-9 and -"
        ).strip()
    valid_user = re.fullmatch(ID_PATTERN, user_id) is not None
    if not valid_user:
        st.warning("A user_id is 3 to 40 characters of a-z, 0-9 and -.")
    if st.session_state.get("active_user") != user_id:  # another user: start a new session
        st.session_state["active_user"] = user_id
        new_session()
    st.markdown(f"**session_id:** `{st.session_state['session_id']}`")
    if st.button("New session", help="A new session_id and an empty chat. Stored facts stay."):
        new_session()
        st.rerun()

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(md(message["content"]))
        else:
            show_reply(message)

question = st.chat_input("Ask about Northwind's policies", disabled=not valid_user)
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant"):
        with st.spinner("Asking the API. A sleeping free instance can take a minute to wake up..."):
            ask_status, ask_data = call_api(
                api_url,
                "POST",
                "/ask",
                json={
                    "question": question,
                    "user_id": user_id,
                    "session_id": st.session_state["session_id"],
                },
            )
        answer_turn = {"role": "assistant", "status": ask_status, "data": ask_data}
        show_reply(answer_turn)
    st.session_state["messages"].append(answer_turn)

# Last, so the list already includes whatever this turn's write gate saved.
with st.sidebar:
    st.divider()
    st.subheader("Memory store")
    if valid_user:
        with st.spinner("Reading the store..."):
            store_status, store_data = call_api(
                api_url, "GET", "/memory", params={"user_id": user_id}
            )
        if store_status != 200:
            show_error(store_status, store_data)
        elif not store_data["facts"]:
            st.caption(f"Nothing stored for {user_id}.")
        else:
            st.caption(f"What the API remembers about {user_id}:")
            for fact in store_data["facts"]:
                with st.container(border=True):
                    st.markdown(f"**{fact['key']}**: {plain(fact['value'])}")
                    updated = fact["updated_at"][:19].replace("T", " ")
                    st.caption(
                        f"source {fact['source']} · session {fact['session_id']} · "
                        f"updated {updated} UTC"
                    )
                    if st.button("Forget", key=f"forget-{user_id}-{fact['key']}"):
                        forget_status, forget_data = call_api(
                            api_url,
                            "DELETE",
                            "/memory",
                            params={"user_id": user_id, "key": fact["key"]},
                        )
                        if forget_status == 200:
                            st.rerun()
                        show_error(forget_status, forget_data)
