from pydantic_ai.messages import ModelRequest


def trim_message_history(messages, max_turns: int = 5):
    """Keep the system prompt and the last N complete conversation turns."""
    if not messages:
        return []

    # 1. Safely extract and protect the system prompt
    system_msgs = []
    if isinstance(messages[0], ModelRequest) and any(
        p.part_kind == "system-prompt" for p in messages[0].parts
    ):
        system_msgs = [messages.pop(0)]

    # 2. Group into discrete turns based specifically on User Prompts
    turns = []
    current_turn = []

    for msg in messages:
        # A new turn strictly starts with a user-prompt, not a tool-return
        is_user_prompt = isinstance(msg, ModelRequest) and any(
            p.part_kind == "user-prompt" for p in msg.parts
        )

        if is_user_prompt:
            if current_turn:
                turns.append(current_turn)
            current_turn = [msg]
        else:
            current_turn.append(msg)

    # Don't forget the very last turn!
    if current_turn:
        turns.append(current_turn)

    # 3. Keep only the last max_turns and glue the system prompt back on
    trimmed_turns = turns[-max_turns:]
    return system_msgs + [msg for turn in trimmed_turns for msg in turn]
