"""
Context builder for grounded LLM answering.

Formats retrieved tickets into XML-delimited untrusted data blocks, escapes
control characters and boundary tag lookalikes to mitigate prompt injection,
enforces configurable ticket and character budgets, and preserves original
ticket IDs for downstream citation validation.
"""
import re
from typing import Any

# Strip ASCII control characters except tab (\x09), newline (\x0a), carriage return (\x0d).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_ticket_text(text: str) -> str:
    """Escape XML boundary characters and strip unsafe control characters."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = cleaned.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return " ".join(cleaned.splitlines()).strip()


def _sanitize_attr(value: Any) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", str(value or ""))
    return (
        cleaned.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .strip()
    )


def build_context(
    tickets: list[dict],
    max_tickets: int = 5,
    max_chars: int = 4000,
) -> dict[str, Any]:
    """Build bounded, sanitized ticket context and track included ticket IDs."""
    if max_tickets < 0:
        raise ValueError("max_tickets must be non-negative.")
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative.")

    if not tickets or max_tickets == 0 or max_chars == 0:
        return {
            "context_text": "",
            "ticket_ids": [],
            "tickets_used": [],
            "truncated": bool(tickets),
        }

    blocks: list[str] = []
    ticket_ids: list[int] = []
    tickets_used: list[dict] = []
    used_chars = 0
    truncated = len(tickets) > max_tickets

    for ticket in tickets[:max_tickets]:
        tid = int(ticket["ticket_id"])
        date = _sanitize_attr(ticket.get("date", ""))
        channel = _sanitize_attr(ticket.get("channel", ""))
        body = sanitize_ticket_text(str(ticket.get("text") or ""))

        prefix = f'<ticket id="{tid}" date="{date}" channel="{channel}">'
        suffix = "</ticket>"
        block = f"{prefix}{body}{suffix}"
        separator_len = 1 if blocks else 0

        if used_chars + separator_len + len(block) > max_chars:
            truncated = True
            if not blocks:
                # Fit a truncated body inside the first tag if budget allows.
                available = max_chars - len(prefix) - len(suffix)
                if available <= 0:
                    break
                ellipsis = "..." if available > 3 else ""
                body_limit = max(0, available - len(ellipsis))
                block = f"{prefix}{body[:body_limit].rstrip()}{ellipsis}{suffix}"
            else:
                break

        blocks.append(block)
        ticket_ids.append(tid)
        tickets_used.append(ticket)
        used_chars += separator_len + len(block)

    return {
        "context_text": "\n".join(blocks),
        "ticket_ids": ticket_ids,
        "tickets_used": tickets_used,
        "truncated": truncated,
    }
