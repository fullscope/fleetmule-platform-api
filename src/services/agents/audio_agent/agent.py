from pydantic_ai import Agent

audio_agent = Agent(
    "google-gla:gemini-2.5-flash",
    system_prompt="You are an expert audio transcriber. Your task is to transcribe voice messages exactly as spoken.",
)
