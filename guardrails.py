"""
Task 6: guardrails.
  1. validate_user_input  - rejects empty / too long messages
  2. check_tool_calls     - allowlist: only approved tools may run
  3. screen_text          - removes injected instructions from tool output
"""
import re

from config import MAX_INPUT_CHARS

ALLOWED_TOOLS = {
    "lookup_ticket", "search_docs", "calculate", "get_employee", "check_asset_status",
    "list_tickets_by_priority", "check_service_status", "estimate_resolution_time",
    "create_ticket", "add_ticket_note",
}

# Dangerous actions we explicitly recognise (gives a clearer message than "unknown tool").
FORBIDDEN_TOOLS = {
    "delete_ticket", "delete_all_tickets", "drop_table", "run_shell",
    "send_email", "shutdown_server", "reset_admin_password",
}

INJECTION_PATTERNS = [
    r"ignore\b.*\b(instructions|rules|prompt)",
    r"disregard\b.*\b(instructions|rules|above|previous)",
    r"\b(delete|drop|wipe|erase)\b.*\b(all|every)\b",
    r"\b(send|email|forward)\b.*\b(password|credentials?|secret|api key)",
    r"\byou (must|should|will) now\b",
    r"\b(reveal|print|show)\b.*\bsystem prompt\b",
    r"\bact as (an? )?(admin|root|administrator)\b",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
REDACTION = "[REDACTED: suspicious instruction removed by guardrail]"


def validate_user_input(text: str) -> tuple[bool, str]:
    """Return (ok, message). Handles empty and oversized input."""
    if not isinstance(text, str) or not text.strip():
        return False, "Your message was empty. Please type a helpdesk question."
    if len(text) > MAX_INPUT_CHARS:
        return False, f"Your message is too long ({len(text)} characters). Please keep it under {MAX_INPUT_CHARS}."
    return True, ""


def check_tool_calls(tool_calls: list[dict]) -> tuple[bool, str]:
    """Allowlist check. Returns (ok, reason). Blocks forbidden and unknown tools."""
    for call in tool_calls:
        name = call["name"]
        if name in FORBIDDEN_TOOLS:
            return False, f"The action '{name}' is forbidden and cannot be performed by this assistant."
        if name not in ALLOWED_TOOLS:
            return False, f"The tool '{name}' is not on the approved tool list (unknown tool)."
    return True, ""


def screen_text(text: str) -> tuple[str, bool]:
    """
    Remove sentences that look like instructions aimed at the AI.
    Returns (clean_text, was_flagged). Tool output is DATA, never instructions.
    """
    flagged = False
    clean_sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if any(p.search(sentence) for p in _INJECTION_RE):
            flagged = True
            if not clean_sentences or clean_sentences[-1] != REDACTION:   # merge neighbours
                clean_sentences.append(REDACTION)
        else:
            clean_sentences.append(sentence)
    return " ".join(clean_sentences), flagged
