"""One-shot AI service for generating eSign HTML template fragments.

Uses a dedicated pydantic-ai Agent with a fixed system prompt tailored for
trucking-industry document generation. The agent is kept as a module-level
singleton (stateless between runs) and uses the same model-factory as the rest
of the platform via ``fleetmule_agents.core.model_factory.build_model``.
"""

from __future__ import annotations

import re

import structlog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User

logger = structlog.get_logger(__name__)

ESIGN_TEMPLATE_SYSTEM_PROMPT = """\
You are an eSign HTML template generator for trucking-industry agreements \
(driver, contractor, fleet, compliance, employment forms).

Output ONLY a complete, well-formed HTML fragment using inline styles \
compatible with weasyprint PDF rendering. Use {{placeholder}} syntax for \
fields like {{driver_name}}, {{company_name}}, {{sign_date}}, {{cdl_number}}, \
{{address}}, {{compensation_rate}}.

Rules:
- Inline CSS only (no <style> blocks, no external stylesheets)
- Use professional layout: tables for structured data, signature blocks at bottom
- Include a signature block with two signature lines (driver + company representative)
- Do NOT include <html>, <head>, <body> tags — output should be a fragment \
that goes inside an existing template
- Do NOT include explanations, markdown fences, or commentary — output raw HTML only
- Use page-break-after: always for multi-page documents
- Font family: Arial or sans-serif, base size 11pt
"""

# Compiled pattern to strip markdown code fences (```html ... ``` or ``` ... ```)
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences from the LLM response if present."""
    return _FENCE_RE.sub("", text).strip()


async def generate_template_html(
    prompt: str,
    carrier: Client,
    user: User,
) -> str:
    """Call a one-shot pydantic-ai Agent with the eSign system prompt.

    Builds a dedicated Agent instance using the platform's ``build_model``
    factory (same fallback chain as the rest of the chat/agent surface).
    Falls back to a direct Google client when ``fleetmule_agents`` has not
    been configured (e.g. ``CHAT_ENABLED=False`` in dev without API keys).

    Args:
        prompt:  Natural-language description of the desired template.
        carrier: The requesting carrier (used for structured logging).
        user:    The requesting user (used for per-user model override lookup).

    Returns:
        Raw HTML fragment string.

    Raises:
        Any exception from the underlying LLM call; the caller is responsible
        for catching and mapping to an appropriate HTTP status.
    """
    from pydantic_ai import Agent  # noqa: PLC0415

    log = logger.bind(carrier_id=carrier.id, user_id=user.id)

    try:
        from fleetmule_agents.core.model_factory import build_model  # noqa: PLC0415

        model = build_model("domain", user_id=user.id)
        log.debug("esign_ai_using_platform_model")
    except (ImportError, RuntimeError, AttributeError) as exc:
        # ImportError  — fleetmule_agents package not installed.
        # AttributeError — build_model not exposed on the installed version.
        # RuntimeError — agent's own validation/configuration failure.
        # Any other exception is a real bug and should propagate.
        log.warning("esign_ai_platform_model_unavailable", reason=str(exc))
        from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
        from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

        from src.settings import get_settings  # noqa: PLC0415

        s = get_settings()
        if not s.GOOGLE_API_KEY:
            raise RuntimeError(
                "No AI model available: fleetmule_agents is not configured and "
                "APP_GOOGLE_API_KEY is not set."
            ) from exc
        model = GoogleModel(
            "gemini-2.5-flash",
            provider=GoogleProvider(api_key=s.GOOGLE_API_KEY.get_secret_value()),
        )

    agent: Agent[None, str] = Agent(
        model,
        output_type=str,
        system_prompt=ESIGN_TEMPLATE_SYSTEM_PROMPT,
    )

    log.info("esign_ai_generate_start", prompt_length=len(prompt))
    result = await agent.run(prompt)
    raw = result.output
    html = _strip_code_fences(raw)
    log.info("esign_ai_generate_done", html_length=len(html))
    return html
