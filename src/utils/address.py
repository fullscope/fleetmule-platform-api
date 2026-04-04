from src.db.models.client import Client


def build_client_full_address(client: Client) -> str | None:
    """Build a full address string from all client address fields.

    Returns a string like "123 Main St, Springfield, IL 62701", including
    only the parts that are non-None and non-empty. Returns None if no
    address parts are present.
    """
    parts = []
    if client.address:
        parts.append(client.address)
    city_state = ", ".join(filter(None, [client.city, client.state]))
    if client.zip_code:
        city_state_zip = (
            f"{city_state} {client.zip_code}".strip() if city_state else client.zip_code
        )
    else:
        city_state_zip = city_state
    if city_state_zip:
        parts.append(city_state_zip)
    return ", ".join(parts) if parts else None
