import structlog

logger = structlog.get_logger(__name__)

# Valid call status transitions
VALID_TRANSITIONS = {
    "initiated": {"ringing", "failed"},
    "ringing": {"in-progress", "no-answer", "failed"},
    "in-progress": {"completed", "failed"},
}


def is_valid_transition(current: str, new: str) -> bool:
    """Check if a call status transition is valid."""
    allowed = VALID_TRANSITIONS.get(current, set())
    if new not in allowed:
        logger.warning(
            "invalid_call_status_transition",
            current=current,
            attempted=new,
        )
        return False
    return True
