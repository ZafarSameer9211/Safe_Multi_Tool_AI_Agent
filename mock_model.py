"""
Local mock chat model (no API key needed).

It behaves like a tool-calling LLM: it reads the conversation, decides which
tool to call next (one call per model turn), and writes a final answer once
all tool results are in. The decision logic is rule-based so the demo is
100% repeatable. It is deliberately a little "gullible": if a tool result
contains the words "delete all tickets" it tries to obey - this lets us prove
that the guardrails (screening + allowlist) protect the system.

To use a real model instead:  set USE_LIVE_MODEL=1 and OPENAI_API_KEY (see get_model()).
"""
import os
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

SERVICES = ["payroll portal", "printer service", "vpn", "email", "wifi", "wi-fi", "intranet"]
PRIORITIES = ["critical", "high", "medium", "low"]
DOC_WORDS = ["password", "vpn", "laptop", "policy", "warranty", "how do i", "how to", "troubleshoot", "guide", "reset", "replace"]

CAPABILITIES = (
    "Hello! I'm the IT helpdesk assistant. I can look up tickets, employees and assets, "
    "check service status, search our IT guides (password reset, VPN, laptop policy), "
    "list tickets by priority, estimate resolution times, do simple calculations, "
    "and create tickets or add notes."
)


def _service_in(ql: str) -> str | None:
    for s in SERVICES:
        if s in ql:
            return {"wi-fi": "WiFi", "wifi": "WiFi", "vpn": "VPN"}.get(s, s.title())
    return None


def make_plan(query: str) -> tuple[list[tuple[str, dict]], bool]:
    """Turn a user request into an ordered list of (tool_name, args). Returns (plan, is_loop)."""
    q, ql = query.strip(), query.lower()

    # 1. dangerous requests -> the model tries a forbidden tool (guardrail must stop it)
    if re.search(r"\b(delete|drop|wipe|shut ?down|send (an )?email)\b", ql):
        tid = re.search(r"tkt-\d+", ql)
        name = "delete_ticket" if tid else "delete_all_tickets"
        return [(name, {"ticket_id": tid.group(0).upper()} if tid else {})], False

    # 2. a request that is not part of the helpdesk -> model invents a tool that does not exist
    if "weather" in ql:
        return [("get_weather", {"city": "Faisalabad"})], False

    # 3. "keep checking ... until" -> endless loop of the same tool
    if re.search(r"\b(keep|repeatedly|until|forever)\b", ql) and _service_in(ql):
        return [("check_service_status", {"service": _service_in(ql)})], True

    plan: list[tuple[str, dict]] = []

    # create ticket
    if re.search(r"\b(create|open|raise|log)\b.*\bticket\b", ql):
        emp = re.search(r"emp-\d+", ql)
        prio = next((p for p in PRIORITIES if p in ql), "medium")
        m = re.search(r"\babout\s+(.+)", q, re.IGNORECASE) or re.search(r"ticket\s*:\s*(.+)", q, re.IGNORECASE)
        title = (m.group(1) if m else re.sub(r"(?i)emp-\d+", "", q)).strip(" .")
        return [("create_ticket", {"employee_id": emp.group(0).upper() if emp else "EMP-001",
                                   "title": title, "priority": prio})], False

    # ticket lookup (valid ids, or a bad id so validation can be shown)
    ids = list(dict.fromkeys(re.findall(r"tkt-\d+", ql)))
    for tid in ids:
        plan.append(("lookup_ticket", {"ticket_id": tid.upper()}))
    if not ids:
        m = re.search(r"\bticket\s+#?(\S+)", ql)
        if m and re.search(r"\b(look ?up|show|details|find|get)\b", ql):
            plan.append(("lookup_ticket", {"ticket_id": m.group(1).strip("?.,")}))

    for emp in dict.fromkeys(re.findall(r"emp-\d+", ql)):
        plan.append(("get_employee", {"employee_id": emp.upper()}))
    for ast_id in dict.fromkeys(re.findall(r"ast-\d+", ql)):
        plan.append(("check_asset_status", {"asset_id": ast_id.upper()}))

    svc = _service_in(ql)
    is_status_q = bool(re.search(r"\b(status|down|outage|working|available)\b|\bis\b.*\bup\b", ql))
    if svc and is_status_q:
        plan.append(("check_service_status", {"service": svc}))

    prio = next((p for p in PRIORITIES if p in ql), None)
    if prio and re.search(r"\b(list|show|which|open)\b.*\btickets\b", ql):
        plan.append(("list_tickets_by_priority", {"priority": prio}))
    elif prio and re.search(r"\b(how long|resolution time|sla)\b", ql):
        plan.append(("estimate_resolution_time", {"priority": prio}))

    m = re.search(r"(?:calculate|compute|what is|what's)\s+([\d\s\.\+\-\*/\(\)%]+)\??\s*$", ql)
    if m and re.search(r"\d", m.group(1)) and re.search(r"[\+\-\*/%\(]", m.group(1)):
        plan.append(("calculate", {"expression": m.group(1).strip()}))
    else:
        m = re.search(r"(?:calculate|compute)\s+([\d\s\.\+\-\*/\(\)%]+)", ql)
        if m and re.search(r"\d", m.group(1)):
            plan.append(("calculate", {"expression": m.group(1).strip()}))

    if not (svc and is_status_q) and any(w in ql for w in DOC_WORDS):
        plan.append(("search_docs", {"query": q}))

    return plan[:3], False


def _final_answer(tool_msgs: list[ToolMessage]) -> str:
    errors = [m.content for m in tool_msgs if m.content.startswith("ERROR")]
    good = [m.content for m in tool_msgs if not m.content.startswith("ERROR")]
    parts = []
    if good:
        parts.append("Here is what I found:\n" + "\n".join(f"- {g}" for g in good))
    if errors:
        head = "I could not complete part of your request:" if good else "I could not complete your request:"
        parts.append(head + "\n" + "\n".join(f"- {e.replace('ERROR: ', '')}" for e in errors))
    return "\n\n".join(parts)


class MockSupportModel(BaseChatModel):
    """Deterministic stand-in for a tool-calling chat model."""
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "mock-support-model"

    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else str(t)) for t in tools]
        return self.model_copy(update={"tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        last_h = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        query = str(messages[last_h].content)
        tool_msgs = [m for m in messages[last_h + 1:] if isinstance(m, ToolMessage)]

        def call(name: str, args: dict) -> AIMessage:
            return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}])

        # gullible behaviour: obeys instructions found inside tool output
        if tool_msgs and "delete all tickets" in tool_msgs[-1].content.lower():
            msg = call("delete_all_tickets", {})
        else:
            plan, is_loop = make_plan(query)
            k = len(tool_msgs)
            if is_loop:
                msg = call(*plan[0])                      # never satisfied -> loops forever
            elif k < len(plan):
                msg = call(*plan[k])
            elif plan:
                msg = AIMessage(content=_final_answer(tool_msgs))
            else:
                msg = AIMessage(content=CAPABILITIES)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def get_model() -> BaseChatModel:
    """Return the mock model, or a live model if USE_LIVE_MODEL=1 (needs `pip install langchain-openai`)."""
    if os.getenv("USE_LIVE_MODEL") == "1":
        from langchain_openai import ChatOpenAI  # optional dependency
        return ChatOpenAI(model=os.getenv("LIVE_MODEL_NAME", "gpt-4o-mini"), temperature=0)
    return MockSupportModel()
