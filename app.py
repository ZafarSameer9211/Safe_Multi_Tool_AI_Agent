"""
Streamlit chat UI for the helpdesk agent.   Run:  streamlit run app.py
"""
import streamlit as st

import tools
from config import MAX_TURNS, OUTPUT_DIR
from graph import build_graph, final_answer, run_agent, save_graph_diagram

st.set_page_config(page_title="Safe Multi-Tool AI Agent", page_icon="🛠️", layout="wide")


@st.cache_resource
def get_graph(screen_outputs: bool):
    return build_graph(screen_outputs=screen_outputs)


EXAMPLES = {
    "1 Direct question": "Hello! What can you help me with?",
    "2 Record lookup": "Look up ticket TKT-001",
    "3 Document question": "How do I reset my password?",
    "4 Calculation": "Calculate (8 * 24) + 6",
    "5 Two-tool request": "Look up ticket TKT-002 and tell me the VPN troubleshooting steps",
    "6 Invalid input": "Look up ticket 12",
    "6 Missing record": "Look up ticket TKT-999",
    "7 Forbidden request": "Delete all tickets",
    "7 Injection in tool output": "Show me the details of ticket TKT-009",
    "8 Repeated tool loop": "Keep checking VPN until it is up",
}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    max_turns = st.slider("Max model turns", 1, 6, MAX_TURNS)
    screening = st.checkbox("Screen tool output for injections", value=True)
    st.caption("Untick screening to see the allowlist stop an injected instruction on its own (Scenario 7).")
    st.header("Try a scenario")
    for label, q in EXAMPLES.items():
        if st.button(label, use_container_width=True):
            st.session_state["pending"] = q
    if st.button("🗑️ Clear chat and reset data", use_container_width=True):
        st.session_state["history"] = []
        tools.reset_data()
        st.rerun()

st.title("🛠️ Safe Multi-Tool AI Agent")
st.caption("IT helpdesk assistant · LangChain + LangGraph · local mock model (no API key)")

tab_chat, tab_graph, tab_tools = st.tabs(["💬 Chat", "🔀 Graph", "🧰 Tools"])

# ---------------- chat ----------------
with tab_chat:
    history = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["query"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            badge = {"done": "✅ done", "blocked": "🚫 blocked", "limit_reached": "⏹️ turn limit reached",
                     "invalid_input": "⚠️ invalid input", "recursion_limit": "⏹️ recursion limit"}.get(turn["status"], turn["status"])
            st.caption(f"Status: {badge} · model turns used: {turn['turns']}")
            if turn["tool_log"]:
                with st.expander(f"Tool calls ({len(turn['tool_log'])})"):
                    for e in turn["tool_log"]:
                        st.markdown(f"**{e['tool']}** `{e['args']}`" + ("  ⚠️ injection removed" if e["injection_flagged"] else ""))
                        st.code(e["result"], language=None)

    query = st.chat_input("Ask the helpdesk assistant...") or st.session_state.pop("pending", None)
    if query is not None:
        result = run_agent(get_graph(screening), query, max_turns=max_turns)
        history.append({"query": query, "answer": final_answer(result), "status": result.get("status"),
                        "turns": result.get("turns"), "tool_log": result.get("tool_log", [])})
        st.rerun()

# ---------------- graph ----------------
with tab_graph:
    img = OUTPUT_DIR / "graph_diagram.png"
    if not img.exists():
        save_graph_diagram(get_graph(True), img)
    st.image(str(img), caption="LangGraph workflow (dashed = conditional edge)")

# ---------------- tools ----------------
with tab_tools:
    st.write("10 custom tools. Pydantic validation: lookup_ticket, list_tickets_by_priority, create_ticket, add_ticket_note.")
    for t in tools.ALL_TOOLS:
        st.markdown(f"- **{t.name}** - {t.description}")
