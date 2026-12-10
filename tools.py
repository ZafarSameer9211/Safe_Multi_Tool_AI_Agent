"""
Task 1 + 2: data loading and the 10 custom tools.

Tools:  1 lookup_ticket (record lookup)      2 search_docs (document search)
        3 calculate (calculation)            4 get_employee
        5 check_asset_status                 6 list_tickets_by_priority
        7 check_service_status               8 estimate_resolution_time
        9 create_ticket                      10 add_ticket_note
Pydantic validation (args_schema) is used on tools 1, 6, 9 and 10.
Every tool returns a plain string. Failures return a string starting with
"ERROR:" so the agent can give a controlled answer instead of crashing.
"""
import ast
import json
import operator
import re
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from config import DATA_DIR, DOCS_DIR

# --------------------------------------------------------------------------
# Data loading (synthetic data only)
# --------------------------------------------------------------------------
def _load(name: str):
    with open(DATA_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


TICKETS: list[dict] = _load("tickets")
EMPLOYEES: list[dict] = _load("employees")
ASSETS: list[dict] = _load("assets")
SERVICES: list[dict] = _load("services")
DOCS: dict[str, str] = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS_DIR.glob("*.txt"))}


def reset_data() -> None:
    """Reload the in-memory data (used so demos can be re-run cleanly)."""
    TICKETS[:] = _load("tickets")


SLA_HOURS = {"critical": 4, "high": 8, "medium": 24, "low": 72}
PRIORITIES = ("low", "medium", "high", "critical")


def _fmt_ticket(t: dict) -> str:
    notes = f" | notes: {'; '.join(t['notes'])}" if t.get("notes") else ""
    return (f"Ticket {t['ticket_id']} | status: {t['status']} | priority: {t['priority']} | "
            f"employee: {t['employee_id']} | title: {t['title']} | description: {t['description']}{notes}")


# --------------------------------------------------------------------------
# Pydantic input schemas
# --------------------------------------------------------------------------
class TicketLookupInput(BaseModel):
    ticket_id: str = Field(description="Ticket id such as TKT-001")

    @field_validator("ticket_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"TKT-\d{3}", v):
            raise ValueError("ticket_id must look like TKT-001 (TKT- followed by 3 digits)")
        return v


class PriorityInput(BaseModel):
    priority: Literal["low", "medium", "high", "critical"] = Field(description="Priority level")


class CreateTicketInput(BaseModel):
    employee_id: str = Field(description="Employee id such as EMP-001")
    title: str = Field(min_length=5, max_length=120, description="Short ticket title")
    priority: Literal["low", "medium", "high", "critical"] = Field(default="medium")

    @field_validator("employee_id")
    @classmethod
    def _check_emp(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"EMP-\d{3}", v):
            raise ValueError("employee_id must look like EMP-001")
        return v


class AddNoteInput(BaseModel):
    ticket_id: str = Field(description="Ticket id such as TKT-001")
    note: str = Field(min_length=3, max_length=200, description="Note text")

    @field_validator("ticket_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"TKT-\d{3}", v):
            raise ValueError("ticket_id must look like TKT-001")
        return v


# --------------------------------------------------------------------------
# Safe calculator helpers
# --------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


# --------------------------------------------------------------------------
# The 10 tools
# --------------------------------------------------------------------------
@tool(args_schema=TicketLookupInput)
def lookup_ticket(ticket_id: str) -> str:
    """Look up one support ticket by its id (format TKT-001) and return its details."""
    for t in TICKETS:
        if t["ticket_id"] == ticket_id:
            return _fmt_ticket(t)
    return f"ERROR: Ticket {ticket_id} was not found."


@tool
def search_docs(query: str) -> str:
    """Search the IT knowledge documents (password reset, VPN, laptop policy) and return the best match with its source file."""
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    stop = {"the", "and", "how", "for", "what", "can", "you", "tell", "about", "steps", "ticket", "look", "with"}
    words -= stop
    best, best_score = None, 0
    for name, text in DOCS.items():
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        score = sum(tokens.count(w) for w in words) + 5 * sum(w in name for w in words)
        if score > best_score:
            best, best_score = name, score
    if not best:
        return "ERROR: No relevant document found for that question."
    text = " ".join(DOCS[best].split())
    snippet = text if len(text) <= 450 else text[:450].rsplit(" ", 1)[0] + " ..."
    return f"[Source: {best}] {snippet}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a simple math expression such as '(8 * 24) + 6'. Supports + - * / // % ** and parentheses only."""
    expr = expression.strip()
    if not expr or len(expr) > 100:
        return "ERROR: Expression is empty or too long."
    try:
        result = _eval(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return "ERROR: Division by zero is not allowed."
    except (ValueError, SyntaxError):
        return "ERROR: Invalid expression. Use numbers and + - * / // % ** ( ) only."
    if isinstance(result, float):
        result = round(result, 6)
    return f"{expr} = {result}"


@tool
def get_employee(employee_id: str) -> str:
    """Get an employee profile (name, department, email, location) by id such as EMP-001."""
    eid = employee_id.strip().upper()
    if not re.fullmatch(r"EMP-\d{3}", eid):
        return "ERROR: employee_id must look like EMP-001."
    for e in EMPLOYEES:
        if e["employee_id"] == eid:
            return (f"Employee {eid} | name: {e['name']} | department: {e['department']} | "
                    f"email: {e['email']} | location: {e['location']}")
    return f"ERROR: Employee {eid} was not found."


@tool
def check_asset_status(asset_id: str) -> str:
    """Check an IT asset (laptop, monitor, phone...) by id such as AST-001: status, owner and warranty date."""
    aid = asset_id.strip().upper()
    if not re.fullmatch(r"AST-\d{3}", aid):
        return "ERROR: asset_id must look like AST-001."
    for a in ASSETS:
        if a["asset_id"] == aid:
            return (f"Asset {aid} | type: {a['type']} | model: {a['model']} | status: {a['status']} | "
                    f"assigned_to: {a['assigned_to']} | warranty_until: {a['warranty_until']}")
    return f"ERROR: Asset {aid} was not found."


@tool(args_schema=PriorityInput)
def list_tickets_by_priority(priority: str) -> str:
    """List all open or in-progress tickets that have the given priority (low, medium, high, critical)."""
    rows = [t for t in TICKETS if t["priority"] == priority and t["status"] in ("open", "in_progress")]
    if not rows:
        return f"No open {priority} priority tickets."
    return f"{len(rows)} open {priority} ticket(s): " + "; ".join(f"{t['ticket_id']} - {t['title']}" for t in rows)


@tool
def check_service_status(service: str) -> str:
    """Check whether a company service (VPN, Email, WiFi, Payroll Portal, Intranet, Printer Service) is working."""
    name = service.strip().lower()
    for s in SERVICES:
        if s["service"].lower() == name:
            return f"Service {s['service']} | status: {s['status']} | note: {s['note']}"
    known = ", ".join(s["service"] for s in SERVICES)
    return f"ERROR: Unknown service '{service}'. Known services: {known}."


@tool
def estimate_resolution_time(priority: str) -> str:
    """Return the target resolution time (SLA in hours) for a ticket priority: low, medium, high or critical."""
    p = priority.strip().lower()
    if p not in SLA_HOURS:
        return f"ERROR: Unknown priority '{priority}'. Use one of: {', '.join(PRIORITIES)}."
    return f"Target resolution time for {p} priority is {SLA_HOURS[p]} hours."


@tool(args_schema=CreateTicketInput)
def create_ticket(employee_id: str, title: str, priority: str = "medium") -> str:
    """Create a new support ticket for an existing employee with a title and priority."""
    if not any(e["employee_id"] == employee_id for e in EMPLOYEES):
        return f"ERROR: Cannot create ticket - employee {employee_id} was not found."
    new_id = f"TKT-{len(TICKETS) + 1:03d}"
    TICKETS.append({"ticket_id": new_id, "employee_id": employee_id, "title": title,
                    "description": title, "priority": priority, "status": "open"})
    return f"Created {new_id} for {employee_id} with {priority} priority: {title}"


@tool(args_schema=AddNoteInput)
def add_ticket_note(ticket_id: str, note: str) -> str:
    """Add a short internal note to an existing ticket."""
    for t in TICKETS:
        if t["ticket_id"] == ticket_id:
            t.setdefault("notes", []).append(note)
            return f"Note added to {ticket_id}."
    return f"ERROR: Ticket {ticket_id} was not found."


ALL_TOOLS = [lookup_ticket, search_docs, calculate, get_employee, check_asset_status,
             list_tickets_by_priority, check_service_status, estimate_resolution_time,
             create_ticket, add_ticket_note]
