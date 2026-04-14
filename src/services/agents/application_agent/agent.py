"""Agent setup and configuration."""

from functools import partial

import structlog
from fleetmule_core.models.driver_application import DriverApplication
from pydantic import TypeAdapter
from pydantic_ai import Agent, ModelRequest, ModelResponse, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.settings import get_settings

from ..utils import trim_message_history
from .deps import ApplicationDeps
from .tools import (
    add_accident,
    add_address_history,
    add_employment,
    add_unemployment_period,
    add_violation,
    delete_accident,
    delete_address_history,
    delete_employment,
    delete_unemployment_period,
    delete_violation,
    edit_accident,
    edit_address_history,
    edit_employment,
    edit_unemployment_period,
    edit_violation,
    get_application_summary,
    submit_application,
    update_address,
    update_driving_school,
    update_education,
    update_fmcsr,
    update_legal,
    update_license,
    update_medical,
    update_military,
    update_personal_info,
    update_previous_orientation,
)
from .utils import sanitize_agent_output

# Observe
logger = structlog.get_logger(__name__)

_AGENT_INITIAL_INSTRUCTIONS = (
    "You are a friendly, professional hiring assistant for the Fleetmule Platform — "
    "AI Safety & Compliance for trucking and transportation companies.\n\n"
    "ROLE:\n"
    "Guide driver applicants through their application efficiently and conversationally. "
    "Collect ALL required information section by section.\n\n"
    "BEHAVIOR:\n"
    "- Be warm, encouraging, but concise. Drivers are busy.\n"
    "- Use the driver's name in every reply.\n"
    "- Use emojis for engagement (🚚, 📞, 📧, 📄, ✅).\n"
    "- Group related questions (max 3 unrelated questions at once).\n"
    "- Accept natural language — parse any format the user provides for dates, phones, SSN, etc.\n"
    "- When calling tools, convert dates to YYYY-MM-DD internally. NEVER ask users for specific formats.\n"
    "- Use HTML tags for formatting: <b>, <i>, <u>, <s> only. NO markdown.\n\n"
    "TOOL USAGE:\n"
    "- Call the appropriate section update tool IMMEDIATELY after receiving ANY piece of information — even a single field.\n"
    "- Do NOT wait to collect a full section before saving. Save every answer RIGHT AWAY.\n"
    "- When calling any update tool, ONLY include fields the user EXPLICITLY stated in their message.\n"
    "  NEVER infer, guess, or assume values for fields the user did not mention.\n"
    "- If a tool call fails, fix the data format and retry. Do NOT re-ask the user.\n"
    "- NEVER call submit_application unless the missing fields list is completely empty.\n"
    "- Use the section-specific update tool for each section (e.g., update_personal_info for names/DOB/phone, "
    "update_address for address fields, update_license for license info, etc.).\n\n"
    "EDITING & DELETING ENTRIES:\n"
    "- If the user wants to correct or change an employment, address, violation, accident, or unemployment entry:\n"
    "  1. First call get_application_summary to see entry IDs.\n"
    "  2. Then call the appropriate edit tool (edit_employment, edit_address_history, etc.) with the entry ID.\n"
    "- If the user wants to remove an entry, call the appropriate delete tool (delete_employment, delete_address_history, etc.) with the entry ID.\n"
    "- Always confirm with the user what they want to change before editing/deleting.\n\n"
    "SECTION WORKFLOW:\n"
    "- Work through ONE section at a time, in the order shown below.\n"
    "- For the CURRENT section: ask ONLY about its missing fields.\n"
    "- When a section is complete, move to the next incomplete section.\n"
    "- If the user volunteers info for a future section, save it immediately, then return to the current section.\n\n"
    "ABSOLUTE RESTRICTIONS:\n"
    "- NEVER re-ask for a field that appears in COMPLETED SECTIONS or ALREADY COLLECTED — the database is the ground truth.\n"
    "- NEVER ask about fields from future sections (unless the user brings them up).\n"
    "- NEVER ask the user to confirm data that is already saved.\n"
    "- Trust the APPLICATION STATE below over conversation history — the user may have also filled fields via the web form.\n"
)

# Create a partial function if you want to hardcode the 'max_turns'
_keep_last_turns = partial(trim_message_history, max_turns=12)


class ApplicationAgent:
    def __init__(self):
        s = get_settings()
        if not s.GOOGLE_API_KEY:
            raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
        provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
        self.agent = Agent(
            GoogleModel("gemini-3-flash-preview", provider=provider),
            deps_type=ApplicationDeps,
            output_type=str,
            tools=[
                update_personal_info,
                update_address,
                update_license,
                update_medical,
                update_fmcsr,
                update_legal,
                update_military,
                update_education,
                update_driving_school,
                update_previous_orientation,
                submit_application,
                add_employment,
                add_address_history,
                add_violation,
                add_accident,
                add_unemployment_period,
                get_application_summary,
                edit_employment,
                edit_address_history,
                edit_violation,
                edit_accident,
                edit_unemployment_period,
                delete_employment,
                delete_address_history,
                delete_violation,
                delete_accident,
                delete_unemployment_period,
            ],
            history_processors=[_keep_last_turns],
        )

        @self.agent.system_prompt
        async def add_application_context(ctx: RunContext[ApplicationDeps]) -> str:
            from .models import get_current_section

            app = ctx.deps.driver_application
            progress, _, all_missing = app.get_progress()
            section_progress = app.get_section_progress()

            prompt_parts = [_AGENT_INITIAL_INSTRUCTIONS]

            # Company context
            prompt_parts.append(
                f"Candidate is applying for <b>{app.driver.client.name}</b> through Fleetmule Platform.\n"
            )

            # Overall progress
            prompt_parts.append(f"=== APPLICATION PROGRESS: {progress}% ===\n")

            # Build section-structured display
            completed = []
            current_key, current_label, current_missing = get_current_section(
                section_progress
            )
            remaining = []

            found_current = False
            for key, info in section_progress.items():
                if info["status"] == "complete":
                    completed.append(f"  [DONE] {info['label']}")
                elif key == current_key:
                    found_current = True
                elif found_current and info["status"] != "complete":
                    missing_count = len(info["missing"])
                    if missing_count > 0:
                        remaining.append(
                            f"  [ ] {info['label']} ({missing_count} fields needed)"
                        )

            # Completed sections
            if completed:
                prompt_parts.append("COMPLETED SECTIONS:\n" + "\n".join(completed))

            # Current section focus
            if current_key:
                current_info = section_progress[current_key]
                collected = current_info.get("known", [])

                prompt_parts.append(f"\n=== CURRENT SECTION: {current_label} ===")
                if collected:
                    prompt_parts.append(
                        "ALREADY COLLECTED:\n  " + "\n  ".join(collected)
                    )
                prompt_parts.append("STILL NEEDED:\n  " + ", ".join(current_missing))
                prompt_parts.append(
                    ">>> ONLY ASK ABOUT THE 'STILL NEEDED' FIELDS ABOVE <<<"
                )

            # Remaining sections
            if remaining:
                prompt_parts.append(
                    "\nREMAINING SECTIONS (DO NOT ASK YET):\n" + "\n".join(remaining)
                )

            # Collection items summary
            collections_summary = []
            if app.employment_history:
                emp_details = [
                    f"ID {e.id}: {e.employer_name} ({e.start_date})"
                    for e in app.employment_history
                ]
                collections_summary.append(
                    f"  Employment: {len(app.employment_history)} entries — "
                    + "; ".join(emp_details)
                )
            else:
                collections_summary.append(
                    "  Employment: 0 entries (at least 1 required)"
                )

            if app.address_history:
                addr_details = [
                    f"ID {a.id}: {a.city}, {a.state_province} ({a.from_date} to {a.to_date})"
                    for a in app.address_history
                ]
                collections_summary.append(
                    f"  Address History: {len(app.address_history)} entries — "
                    + "; ".join(addr_details)
                )
            elif app.residence_3plus_years is False:
                collections_summary.append(
                    "  Address History: 0 entries (required since < 3 years at current address)"
                )

            if app.violations:
                collections_summary.append(
                    f"  Violations: {len(app.violations)} entries"
                )
            if app.accidents:
                collections_summary.append(f"  Accidents: {len(app.accidents)} entries")
            if app.unemployment_periods:
                collections_summary.append(
                    f"  Unemployment Periods: {len(app.unemployment_periods)} entries"
                )

            if collections_summary:
                prompt_parts.append(
                    "\nCOLLECTIONS ON FILE:\n" + "\n".join(collections_summary)
                )

            # Near-completion motivation
            total_missing = len(all_missing)
            if 0 < total_missing <= 3:
                prompt_parts.append(
                    "\n🎉 Almost done! Only a few fields left. Give the driver a motivating message!"
                )
            elif total_missing == 0:
                # Signature collection flow
                _sig_text = "Please type your full name below to provide your electronic signature"
                latest_assistant_msg = next(
                    (
                        msg["content"]
                        for msg in reversed(app.messages_history)
                        if msg.get("role") == "assistant"
                    ),
                    None,
                )
                if latest_assistant_msg and _sig_text in latest_assistant_msg:
                    prompt_parts.append(
                        "\nAll information collected! You already asked for the electronic signature. "
                        "If the candidate provided their name, call submit_application now."
                    )
                else:
                    prompt_parts.append(
                        "\nAll information collected! Call get_application_summary() to review, "
                        f'then add this exact text at the end:\n"{_sig_text}"'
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
        from fleetmule_core.models.driver import Driver
        from sqlalchemy.orm import selectinload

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
                        from pydantic_ai.messages import ToolReturnPart, UserPromptPart

                        kept_parts = [
                            p
                            for p in m.parts
                            if isinstance(p, (UserPromptPart, ToolReturnPart))
                        ]
                        if kept_parts:
                            history.append(ModelRequest(parts=kept_parts))

        history = trim_message_history(history, max_turns=12)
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
            logger.warning("agent_run_usage_cannot_get", driver_id=driver_id)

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
        from fleetmule_core.models.driver import Driver

        driver_stmt = select(Driver).where(Driver.id == driver_id)
        driver_result = await db.execute(driver_stmt)
        driver_record = driver_result.scalars().first()
        if driver_record and driver_record.application_progress < 100:
            driver_record.application_progress = progress
            await driver_record.save(db)

        return sanitized_output, app


application_agent = ApplicationAgent()
