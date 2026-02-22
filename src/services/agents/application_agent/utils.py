import re


def sanitize_agent_output(text: str) -> str:
    """Convert markdown formatting to HTML tags and clean up output."""
    if not text:
        return text

    # Convert markdown bold to HTML
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)

    # Convert markdown italic to HTML
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"_(.+?)_", r"<i>\1</i>", text)

    # Convert markdown strikethrough to HTML
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text)

    # Convert markdown underline (not standard, but common)
    text = re.sub(r"__(.+?)__", r"<u>\1</u>", text)

    # Convert markdown lists to bullet points
    text = re.sub(r"^[-*]\s+", "● ", text, flags=re.MULTILINE)

    # Clean up HTML list tags if present
    text = text.replace("<li>", "● ").replace("</li>", "")
    text = text.replace("<ul>", "").replace("</ul>", "")
    text = text.replace("<ol>", "").replace("</ol>", "")

    # Remove code block markdown and convert to text
    text = re.sub(r"```[\w]*\n", "", text)
    text = text.replace("```", "")

    # Remove inline code markdown
    text = re.sub(r"`(.+?)`", r"\1", text)

    return text
