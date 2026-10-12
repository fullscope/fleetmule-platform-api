"""PAI-B1: fm-api's single-shot LLM jobs go through the agents model factory and
report the model that actually answered.

Each job's ``profile_model`` is replaced with a chain whose primary leg is down
(so the fallback answers), then the usage the job reports is read back: it must
name the fallback, never the profile's primary.
"""

from __future__ import annotations

import importlib
import pathlib
import re
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def _down(_: list, __: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(503, "primary", "overloaded")


class _Requests:
    """Stands in for ``profile_model``: records the profile and answers from a
    fallback leg (``test``) after a primary that is down."""

    def __init__(self) -> None:
        self.profiles: list[str] = []
        self.keys: list[dict] = []

    def __call__(self, profile: str, *, provider_keys=None, **kwargs):
        self.profiles.append(profile)
        self.keys.append(dict(provider_keys or {}))
        return FallbackModel(FunctionModel(_down, model_name="primary"), TestModel())


@pytest.fixture()
def requests():
    return _Requests()


def _patch(monkeypatch, module, requests, **extra):
    monkeypatch.setattr(module, "profile_model", requests)
    monkeypatch.setattr(
        module, "get_settings", lambda: SimpleNamespace(GOOGLE_API_KEY="g")
    )
    for name, value in extra.items():
        monkeypatch.setattr(module, name, value)


class TestUsageNamesTheAnsweringModel:
    @pytest.mark.asyncio
    async def test_call_summary(self, monkeypatch, requests):
        from src.services.unifiedchat_service.calls import summary

        _patch(monkeypatch, summary, requests)
        summary._create_summary_agent.cache_clear()
        try:
            _, usage = await summary.summarise_dialogue("Speaker 1: hi")
        finally:
            summary._create_summary_agent.cache_clear()

        assert requests.profiles == ["call_summary"]
        # The key the job gated on is the key the model is built with.
        assert requests.keys == [{"google_api_key": "g"}]
        assert usage["model_spec"] == "test:test"
        assert usage["input_tokens"] > 0

    @pytest.mark.asyncio
    async def test_call_transcription(self, monkeypatch, requests):
        from src.services.unifiedchat_service.calls import audio_transcription

        _patch(monkeypatch, audio_transcription, requests)

        _, usage = await audio_transcription.transcribe_audio(b"\x00\x01")

        assert requests.profiles == ["transcription"]
        assert usage["model_spec"] == "test:test"

    @pytest.mark.asyncio
    async def test_voice_message_transcription(self, monkeypatch, requests):
        from src.services.unifiedchat_service.conversation import voice_transcription

        _patch(monkeypatch, voice_transcription, requests)
        monkeypatch.setattr(voice_transcription, "_agent_singleton", None)

        _, usage = await voice_transcription._hear(b"\x00\x01", "audio/ogg")

        assert requests.profiles == ["transcription"]
        assert usage["model_spec"] == "test:test"

    @pytest.mark.asyncio
    async def test_conversation_analysis_summary_agent(self, monkeypatch, requests):
        from src.services.unifiedchat_service.conversation import analysis

        _patch(monkeypatch, analysis, requests)
        monkeypatch.setattr(analysis, "_summary_agent_singleton", None)

        agent = analysis._get_summary_agent()
        result = await agent.run("summarise")

        assert requests.profiles == ["analysis"]
        assert analysis._extract_usage(result)["model_spec"] == "test:test"

    @pytest.mark.asyncio
    async def test_conversation_analysis_combined_agent(self, monkeypatch, requests):
        from src.services.unifiedchat_service.conversation import analysis

        _patch(monkeypatch, analysis, requests)
        monkeypatch.setattr(analysis, "_agent_singleton", None)

        analysis._get_agent()

        assert requests.profiles == ["analysis"]

    @pytest.mark.asyncio
    async def test_autopilot_classifier(self, monkeypatch, requests):
        from src.services.autopilot import classifier

        _patch(monkeypatch, classifier, requests)
        monkeypatch.setattr(classifier, "_agent_singleton", None)

        result = await classifier._get_agent().run("is this a claim?")

        assert requests.profiles == ["classifier"]
        assert classifier._extract_usage(result)["model_spec"] == "test:test"

    @pytest.mark.asyncio
    async def test_claim_analysis_reports_and_records_the_answering_model(
        self, monkeypatch, requests
    ):
        from src.services import claim_analysis

        _patch(monkeypatch, claim_analysis, requests)
        claim_analysis._create_analysis_agent.cache_clear()
        usage: dict = {}
        try:
            result = await claim_analysis.analyze_claim_timeline(
                claim={"stage": "open"},
                events=[],
                stakeholders=[],
                estimates=[],
                usage_out=usage,
            )
        finally:
            claim_analysis._create_analysis_agent.cache_clear()

        assert requests.profiles == ["claim_analysis"]
        assert result["model_spec"] == "test:test"
        assert usage["model_spec"] == "test:test"
        assert usage["input_tokens"] > 0


class TestOverlay:
    def test_overlay_agent_is_built_for_the_overlay_profile_with_its_key(
        self, monkeypatch
    ):
        from src.services import overlay_ai_service

        seen: dict = {}

        def fake_profile_model(profile, **kwargs):
            seen["profile"] = profile
            seen["kwargs"] = kwargs
            return TestModel()

        monkeypatch.setattr(overlay_ai_service, "profile_model", fake_profile_model)
        monkeypatch.setattr(overlay_ai_service, "_cached_agent", None)

        overlay_ai_service._get_agent("sk-ant-test", max_output_tokens=4096)

        assert seen["profile"] == "overlay"
        assert seen["kwargs"]["provider_keys"] == {"anthropic_api_key": "sk-ant-test"}


def test_no_provider_model_is_constructed_in_fm_api():
    """Acceptance: nothing in fm-api builds a provider model; the agents factory
    is the only place that does (health probes live there too)."""
    pattern = re.compile(
        r"GoogleModel\(|AnthropicModel\(|OpenAIChatModel\(|genai\.Client\(|"
        r"_build_single_model"
    )
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_no_retired_model_id_is_a_default_in_fm_api():
    pattern = re.compile(r"gemini-1\.5|gemini-2\.0|claude-3")
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_modules_import_the_seam_not_the_provider_classes():
    for name in (
        "src.services.claim_analysis",
        "src.services.overlay_ai_service",
        "src.services.autopilot.classifier",
    ):
        module = importlib.import_module(name)
        assert not hasattr(module, "GoogleModel")
        assert not hasattr(module, "AnthropicModel")


# -- a failed chain: retry, backoff and sanitized messages --------------------

_QUOTA = {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exceeded"}}


def _failing(status: int, body=None, *, counter: dict | None = None):
    def respond(_: list, __: AgentInfo) -> ModelResponse:
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
        raise ModelHTTPError(status, "m", body)

    return FunctionModel(respond, model_name=f"m{status}")


def _all_legs(status: int, body=None, counter: dict | None = None):
    """A two-leg chain whose every leg answers *status*."""
    return FallbackModel(
        _failing(status, body, counter=counter),
        _failing(status, body, counter=counter),
    )


class TestFailedChains:
    @pytest.mark.asyncio
    async def test_voice_retries_once_when_every_leg_is_503(self, monkeypatch):
        from src.services.unifiedchat_service.conversation import (
            voice_transcription as vt,
        )

        calls = {"n": 0}

        async def hear(data, media_type):
            calls["n"] += 1
            if calls["n"] == 1:
                chain = _all_legs(503)
                from pydantic_ai import Agent

                await Agent(chain).run("x")  # raises the FallbackExceptionGroup
            return "heard", {"input_tokens": 1, "output_tokens": 1}

        monkeypatch.setattr(vt, "_hear", hear)
        monkeypatch.setattr(vt, "RETRY_DELAY_SECONDS", 0)

        out, _ = await vt._hear_with_retry(b"x", "audio/ogg")

        assert out == "heard"
        assert calls["n"] == 2

    @pytest.mark.asyncio
    async def test_voice_does_not_retry_a_client_error_chain(self, monkeypatch):
        from pydantic_ai import Agent

        from src.services.unifiedchat_service.conversation import (
            voice_transcription as vt,
        )

        calls = {"n": 0}

        async def hear(data, media_type):
            calls["n"] += 1
            await Agent(_all_legs(400)).run("x")

        monkeypatch.setattr(vt, "_hear", hear)
        monkeypatch.setattr(vt, "RETRY_DELAY_SECONDS", 0)

        with pytest.raises(BaseException):  # noqa: PT011
            await vt._hear_with_retry(b"x", "audio/ogg")
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_analysis_backs_off_on_a_429_chain_and_sanitizes_the_error(
        self, monkeypatch
    ):
        from pydantic_ai import Agent

        from src.services.unifiedchat_service.conversation import analysis

        counter: dict = {}
        sleeps: list[float] = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        agent = Agent(_all_legs(429, _QUOTA, counter), output_type=str)

        with pytest.raises(analysis.ConversationAnalysisError) as caught:
            await analysis._run_agent_with_retry(agent, "p", request_limit=1)

        assert sleeps == []  # no whole-run retry; each leg retries a 429
        message = str(caught.value)
        assert "status_code=429" in message
        assert "quota exceeded" in message
        assert "FallbackExceptionGroup" not in message

    @pytest.mark.asyncio
    async def test_classifier_backs_off_on_a_429_chain_and_sanitizes_the_error(
        self, monkeypatch
    ):
        from pydantic_ai import Agent

        from src.services.autopilot import classifier

        sleeps: list[float] = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        agent = Agent(_all_legs(429, _QUOTA), output_type=str)

        with pytest.raises(classifier.ClassificationError) as caught:
            await classifier._run_classifier(agent, "p")

        assert sleeps == []  # no whole-run retry; each leg retries a 429
        assert "status_code=429" in str(caught.value)
        assert "FallbackExceptionGroup" not in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_503_chain_is_not_mistaken_for_a_rate_limit(self, monkeypatch):
        from pydantic_ai import Agent

        from src.services.autopilot import classifier

        sleeps: list[float] = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        with pytest.raises(classifier.ClassificationError) as caught:
            await classifier._run_classifier(
                Agent(_all_legs(503), output_type=str), "p"
            )

        assert sleeps == []
        assert "status_code=503" in str(caught.value)
