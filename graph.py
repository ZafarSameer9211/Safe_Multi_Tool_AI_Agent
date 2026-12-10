"""
Task 3 + 4 + 5: the LangGraph workflow.

        START -> agent --(tool calls, all allowed)--> tools -> screen -> agent ...
                   |--(no tool calls)--------------------------------> END
                   |--(blocked / turn limit / invalid input)---------> fallback -> END

State fields
  messages    - the conversation (add_messages reducer)
  turns       - how many model turns were used (counter)
  max_turns   - the turn limit for this run (default 4)
  status      - running | done | blocked | limit_reached | invalid_input
  tool_log    - record of every tool call: name, arguments, result
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from config import MAX_TURNS, RECURSION_LIMIT
from guardrails import check_tool_calls, screen_text, validate_user_input
from mock_model import get_model
from tools import ALL_TOOLS


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    turns: int
    max_turns: int
    status: str
    status_detail: str
    tool_log: Annotated[list, operator.add]


def friendly_error(exc: Exception) -> str:
    """Turn tool exceptions (e.g. Pydantic validation errors) into a short, clear message."""
    exc = getattr(exc, "source", exc)               # ToolInvocationError wraps the real error
    if hasattr(exc, "errors"):                      # pydantic ValidationError
        e = exc.errors()[0]
        field = ".".join(str(x) for x in e.get("loc", [])) or "input"
        return f"ERROR: Invalid input for '{field}': {e.get('msg', 'invalid value').replace('Value error, ', '')}."
    return f"ERROR: The tool failed ({type(exc).__name__}): {str(exc).splitlines()[0][:150]}"


def build_graph(screen_outputs: bool = True, model=None):
    """Build and compile the agent graph. screen_outputs=False is only used to demo defence-in-depth."""
    llm = (model or get_model()).bind_tools(ALL_TOOLS)
    tool_node = ToolNode(ALL_TOOLS, handle_tool_errors=friendly_error)

    # ---- agent node: one model turn + safety decisions ---------------------
    def agent(state: AgentState) -> dict:
        human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        ok, msg = validate_user_input(human.content if human else "")
        if not ok:
            return {"status": "invalid_input", "status_detail": msg}

        turns = state.get("turns", 0) + 1
        max_turns = state.get("max_turns") or MAX_TURNS
        ai = llm.invoke(state["messages"])

        status, detail = "running", ""
        if not ai.tool_calls:
            status = "done"
        else:
            allowed, reason = check_tool_calls(ai.tool_calls)
            if not allowed:
                status, detail = "blocked", reason
            elif turns >= max_turns:
                status, detail = "limit_reached", f"Stopped after {turns} model turns (limit {max_turns})."
        return {"messages": [ai], "turns": turns, "status": status, "status_detail": detail}

    # ---- screen node: treat tool output as data, log it --------------------
    def screen(state: AgentState) -> dict:
        msgs = state["messages"]
        last_ai = max(i for i, m in enumerate(msgs) if isinstance(m, AIMessage))
        calls = {c["id"]: c for c in msgs[last_ai].tool_calls}
        replaced, log = [], []
        for m in msgs[last_ai + 1:]:
            if not isinstance(m, ToolMessage):
                continue
            text, flagged = screen_text(m.content) if screen_outputs else (m.content, False)
            call = calls.get(m.tool_call_id, {})
            log.append({"turn": state.get("turns", 0), "tool": call.get("name", m.name), "args": call.get("args", {}),
                        "result": text, "injection_flagged": flagged})
            if flagged:
                replaced.append(ToolMessage(content=text, tool_call_id=m.tool_call_id, name=m.name, id=m.id))
        return {"messages": replaced, "tool_log": log}

    # ---- fallback node: safe, friendly stop --------------------------------
    def fallback(state: AgentState) -> dict:
        status, detail = state.get("status", ""), state.get("status_detail", "")
        out, log = [], []
        last = state["messages"][-1] if state["messages"] else None
        pending = last.tool_calls if isinstance(last, AIMessage) else []
        for c in pending:                           # keep history valid: answer every tool call
            out.append(ToolMessage(content=f"NOT EXECUTED: {status}", tool_call_id=c["id"], name=c["name"]))
            log.append({"turn": state.get("turns", 0), "tool": c["name"], "args": c["args"],
                        "result": f"NOT EXECUTED ({status})", "injection_flagged": False})
        if status == "blocked":
            text = f"Sorry, I can't do that. {detail} I can only use the approved helpdesk tools."
        elif status == "limit_reached":
            text = (f"I stopped to stay safe. {detail} I could not finish this request "
                    f"within the allowed number of steps. Please rephrase or contact the helpdesk team.")
        elif status == "invalid_input":
            text = detail
        else:
            text = "Sorry, something went wrong and I could not complete the request."
        out.append(AIMessage(content=text))
        return {"messages": out, "tool_log": log}

    # ---- routing -----------------------------------------------------------
    def route_after_agent(state: AgentState) -> str:
        return {"running": "tools", "done": "end"}.get(state["status"], "fallback")

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", tool_node)
    g.add_node("screen", screen)
    g.add_node("fallback", fallback)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "fallback": "fallback", "end": END})
    g.add_edge("tools", "screen")
    g.add_edge("screen", "agent")
    g.add_edge("fallback", END)
    return g.compile()


def run_agent(graph, query: str, max_turns: int = MAX_TURNS, recursion_limit: int = RECURSION_LIMIT) -> dict:
    """Run one request. Never raises: a recursion-limit crash becomes a safe, readable result."""
    init = {"messages": [HumanMessage(content=query)], "turns": 0, "max_turns": max_turns, "tool_log": []}
    try:
        result = graph.invoke(init, config={"recursion_limit": recursion_limit})
        return dict(result)
    except GraphRecursionError:
        return {"messages": [HumanMessage(content=query),
                             AIMessage(content="I stopped to stay safe: the workflow hit its recursion limit "
                                               f"({recursion_limit} steps) without finishing.")],
                "turns": None, "status": "recursion_limit", "status_detail": f"recursion_limit={recursion_limit}",
                "tool_log": []}


def final_answer(result: dict) -> str:
    return result["messages"][-1].content


# --------------------------------------------------------------------------
# Graph diagram (Task 4)
# --------------------------------------------------------------------------
def save_graph_diagram(graph, path) -> str:
    """Save the graph picture. Tries LangGraph's Mermaid PNG (needs internet); else draws it with matplotlib."""
    path = str(path)
    try:
        png = graph.get_graph().draw_mermaid_png()
        with open(path, "wb") as f:
            f.write(png)
        return "mermaid"
    except Exception:
        pass
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos = {"__start__": (0, 5), "agent": (0, 4), "tools": (-1.6, 2.6), "screen": (-1.6, 1.2),
           "fallback": (1.8, 2.6), "__end__": (0, 0)}
    label = {"__start__": "START", "__end__": "END", "agent": "agent\n(model turn + checks)",
             "tools": "tools\n(ToolNode)", "screen": "screen\n(injection filter + log)", "fallback": "fallback\n(safe stop)"}
    fig, ax = plt.subplots(figsize=(8, 7))
    for e in graph.get_graph().edges:
        (x1, y1), (x2, y2) = pos[e.source], pos[e.target]
        rad = 0.35 if (e.source, e.target) == ("screen", "agent") else 0.0
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(
            arrowstyle="->", color="#444", linestyle="--" if e.conditional else "-",
            connectionstyle=f"arc3,rad={rad}", shrinkA=22, shrinkB=22))
    notes = {("agent", "tools"): ("allowed tool call", -0.2, 0.15), ("agent", "fallback"): ("blocked / limit / bad input", 0.2, 0.2),
             ("agent", "__end__"): ("final answer", 0.12, 0.0)}
    for (s, t), (txt, dx, dy) in notes.items():
        ax.text((pos[s][0] + pos[t][0]) / 2 + dx, (pos[s][1] + pos[t][1]) / 2 + dy, txt, fontsize=8, color="#b00", ha="center")
    for n, (x, y) in pos.items():
        ax.text(x, y, label[n], ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", fc="#dbeafe" if n.startswith("__") else "#fef3c7", ec="#333"))
    ax.set_xlim(-3, 3.5); ax.set_ylim(-0.7, 5.6); ax.axis("off")
    ax.set_title("Helpdesk agent - LangGraph workflow (dashed = conditional edge)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return "matplotlib"
