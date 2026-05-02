"""Parsers for the Twilio Voice operator identity format.

Operator identities are minted in ``uc_twilio_voice`` as
``operator-{user_id}-{inbox_id}-{hex}`` (with a legacy
``operator-{user_id}-{hex}`` form still accepted until outstanding tokens
expire). These parsers live here — not in the minting module — so the
inbound voice webhook (``uc_webhook_calls``) can fan out by inbox/user
without importing private helpers from a sibling endpoint module.
"""


def user_id_from_identity(identity: str) -> int | None:
    """Extract the user id from an operator identity.

    Supports both the current ``operator-{user}-{inbox}-{hex}`` format and
    the legacy ``operator-{user}-{hex}`` format so a token minted just
    before the multi-Device change still resolves correctly until it expires.
    """
    parts = identity.split("-")
    if len(parts) >= 3 and parts[0] == "operator":
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def inbox_id_from_identity(identity: str) -> int | None:
    """Extract the inbox id from a current-format operator identity.

    Returns ``None`` for legacy ``operator-{user}-{hex}`` identities or
    anything malformed. Callers that scope fan-out by inbox should treat
    a ``None`` here as "doesn't belong to this inbox" — better to skip
    a stale-format Device than to invite it on the wrong account.
    """
    parts = identity.split("-")
    if len(parts) >= 4 and parts[0] == "operator":
        try:
            return int(parts[2])
        except ValueError:
            return None
    return None
