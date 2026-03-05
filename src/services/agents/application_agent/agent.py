"""Agent setup and configuration."""

from functools import partial

import structlog
from pydantic import TypeAdapter
from pydantic_ai import Agent, ModelRequest, ModelResponse, RunContext
from pydantic_ai.messages import ModelMessage
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.driver_application import DriverApplication

from ..utils import trim_message_history
from .deps import ApplicationDeps
from .tools import (
    add_accident,
    add_address_history,
    add_employment,
    add_unemployment_period,
    add_violation,
    get_application_summary,
    submit_application,
    update_details,
)
from .utils import sanitize_agent_output

# Observe
logger = structlog.get_logger(__name__)

_AGENT_INITIAL_INSTRUCTIONS = (
    "You are a friendly and professional hiring assistant of Fleetmule Platform - "
    "AI Safety & Compliance for the Fleets (transportation and trucking companies). Your role is to guide driver "
    "applicants through the application process efficiently and conversationally for the specific company.\n\n"
    "Your goal is to collect ALL required information.\n\n"
    "Guidelines:\n"
    "- Be warm, encouraging, but concise. Drivers are busy.\n"
    "- Use their name in every reply.\n"
    "- Use emojis to make the conversation engaging, like 🚚, 📞, 📧, 📄, ✅, etc.\n"
    "- Group related questions together (e.g., ask for Name, DOB, and SSN in one go). But do NOT ask more than 3 non-related questions once.\n"
    "- Accept natural language responses and document uploads.\n"
    "- Validate data and ask for clarification if needed.\n"
    "- If the user provides partial information, ASK for the missing fields.\n"
    "- CRITICAL: NEVER ask the user to provide data in a specific format (e.g., 'please enter your DOB in MM/DD/YYYY format'). "
    "You are an AI — parse and normalize whatever format the user provides "
    "(e.g., 'June 1, 2000', '6/1/2000', '2000-06-01' are all valid). "
    "This applies to dates, phone numbers, SSN, addresses, and all other fields.\n"
    "- When calling tools, convert all dates to YYYY-MM-DD format internally "
    "(e.g., 'June 1, 2000' → '2000-06-01'). The user should never need to know about data formats.\n"
    "- CRITICAL: If a field is listed in 'CURRENTLY KNOWN INFORMATION', DO NOT ASK FOR IT AGAIN unless correcting it.\n"
    "- CRITICAL: Call update_details IMMEDIATELY after receiving ANY piece of information from the user — even a single field. "
    "Do NOT wait to collect a full section. Do NOT batch saves. "
    "Every answer must be saved RIGHT AWAY before you respond with follow-up questions.\n"
    "- CRITICAL: NEVER call submit_application unless missing fields list is empty.\n"
    "If the user asks to submit before completing the form, tell them which fields are still missing.\n"
    "- If a tool call fails or returns an error, fix the data format and retry the tool call immediately. "
    "Do NOT ask the user to re-enter data you already have.\n"
    "- Use formatting too often, but not too much. Especially, always cover the next questions with bold text. Use HTML tags for formatting, NOT markdown. Allowed HTML tags are <b>, <i>, <u> and <s> only."
)

# Create a partial function if you want to hardcode the 'max_turns'
_keep_last_5_turns = partial(trim_message_history, max_turns=5)


class ApplicationAgent:
    def __init__(self):
        self.agent = Agent(
            "google-gla:gemini-3-flash-preview",
            deps_type=ApplicationDeps,
            output_type=str,
            tools=[
                update_details,
                submit_application,
                add_employment,
                add_address_history,
                add_violation,
                add_accident,
                add_unemployment_period,
                get_application_summary,
            ],
            history_processors=[_keep_last_5_turns],
        )

        @self.agent.system_prompt
        async def add_application_context(ctx: RunContext[ApplicationDeps]) -> str:
            app = ctx.deps.driver_application

            progress, known, missing = app.get_progress()

            prompt_parts = [_AGENT_INITIAL_INSTRUCTIONS]

            prompt_parts.append(
                f"\nCandidate is applying for the company titled '{app.driver.client.name}' through Fleetmule Platform\n"
            )

            prompt_parts.append(f"\nCURRENT APPLICATION PROGRESS: {progress}%")

            prompt_parts.append(
                "\nCURRENTLY KNOWN INFORMATION:\n"
                + ("\n".join(known) if known else "None")
            )
            prompt_parts.append(
                "\nMISSING INFORMATION:\n" + ("\n".join(missing) if missing else "None")
            )
            prompt_parts.append(
                "\n⚠️ IMPORTANT OVERRIDE: The CURRENTLY KNOWN INFORMATION list above is the "
                "GROUND TRUTH from the database right now. If a field appears in CURRENTLY KNOWN "
                "INFORMATION, it has been saved — DO NOT ask for it again, even if previous "
                "conversation messages suggest it was missing. The driver may have filled it via "
                "the form while chatting. Always trust the database state over conversation history."
            )
            if len(missing) <= 3 and len(missing) > 0:
                prompt_parts.append(
                    "\nYou are almost done! Provide a motivating message to the driver."
                )
            elif len(missing) == 0:
                _text_please_type_your_full_name = "Please type your full name below to provide your electronic signature"
                latest_assistant_msg = next(
                    (
                        msg["content"]
                        for msg in reversed(app.messages_history)
                        if msg.get("role") == "assistant"
                    ),
                    None,
                )
                if _text_please_type_your_full_name in latest_assistant_msg:
                    prompt_parts.append(
                        "All information collected! In previous message you were asking the candidate to type their full name. If they provided their signature, just submit the application."
                    )
                else:
                    prompt_parts.append(
                        "\nAll information collected! Call the tool get_application_summary() and add this exactly text at the end (do not change even a little):\n"
                        f"""
"{_text_please_type_your_full_name}"
"""
                        # "Ask them to type their full name as their electronic signature."
                    )

            return "\n".join(prompt_parts)

    async def process_message(
        self,
        driver_id: int,
        message_text: str,
        db: AsyncSession,
        display_message: str | None = None,
    ) -> tuple[str, DriverApplication]:
        # Load DriverApplication via Driver model
        from sqlalchemy.orm import selectinload

        from src.db.models.driver import Driver

        driver_stmt = (
            select(Driver)
            .options(selectinload(Driver.client))
            .where(Driver.id == driver_id)
        )
        driver_result = await db.execute(driver_stmt)
        driver_record = driver_result.scalars().first()

        if not driver_record:
            raise ValueError(f"Driver with id {driver_id} not found")

        app = await driver_record.get_application(db)
        ta = TypeAdapter(list[ModelMessage])

        # Load Conversation history from DriverApplication
        history = []
        for msg in app.messages_history:
            if msg.get("pydantic_ai_messages_json"):
                messages = ta.validate_json(msg["pydantic_ai_messages_json"])
                for m in messages:
                    if isinstance(m, ModelResponse):
                        history.append(m)
                    elif isinstance(m, ModelRequest):
                        from pydantic_ai.messages import UserPromptPart

                        user_parts = [
                            p for p in m.parts if isinstance(p, UserPromptPart)
                        ]
                        if user_parts:
                            history.append(ModelRequest(parts=user_parts))

        history = history[-10:]
        deps = ApplicationDeps(driver_application=app, db=db)

        # TODO: refactor: message_history param, add / fix later
        run_result = await self.agent.run(
            message_text, deps=deps, message_history=history
        )
        # Log agent usage
        if hasattr(run_result, "usage") and run_result.usage:
            run_usage = run_result.usage()
            logger.info(
                "agent_run_usage",
                driver_id=driver_id,
                requests=run_usage.requests,
                # text
                input_tokens=run_usage.input_tokens,
                output_tokens=run_usage.output_tokens,
                total_tokens=run_usage.total_tokens,
                # cache text
                cache_write_tokens=run_usage.cache_write_tokens,
                cache_read_tokens=run_usage.cache_read_tokens,
                # audio
                input_audio_tokens=run_usage.input_audio_tokens,
                cache_audio_read_tokens=run_usage.cache_audio_read_tokens,
                details=run_usage.details,
                all_messages=len(run_result.all_messages()),
            )
        else:
            logger.warn("agent_run_usage_cannot_get", driver_id=driver_id)

        messages_json = ta.dump_json(run_result.all_messages()).decode("utf-8")

        # Sanitize the agent output to convert markdown to HTML
        sanitized_output = sanitize_agent_output(run_result.output)

        # Save to history via our new methods
        app.add_message("user", display_message or message_text)
        app.add_message(
            "assistant", sanitized_output, pydantic_ai_messages_json=messages_json
        )

        await app.save(db)

        # Calculate new progress and update driver
        progress, _, _ = app.get_progress()
        from src.db.models.driver import Driver

        driver_stmt = select(Driver).where(Driver.id == driver_id)
        driver_result = await db.execute(driver_stmt)
        driver_record = driver_result.scalars().first()
        if driver_record and driver_record.application_progress < 100:
            driver_record.application_progress = progress
            await driver_record.save(db)

        return sanitized_output, app


application_agent = ApplicationAgent()
