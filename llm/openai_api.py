from openai import OpenAI
from config.settings import settings
from typing import List, Dict, Optional

client = OpenAI(
    api_key=settings.GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def call_gemini_api(prompt: str, context_window: Optional[List[Dict[str, str]]] = None, max_context_messages: int = 10):
    """
    Call Gemini API with context window support.

    Args:
        prompt: The user's current query
        context_window: List of previous messages in format [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        max_context_messages: Maximum number of previous messages to keep (default 10)

    Returns:
        The assistant's message response
    """
    # Start with system message
    messages = [{"role": "system", "content": "You are a helpful assistant."}]

    # Add context window if provided (keep only the last N messages)
    if context_window:
        # Limit the context window to max_context_messages
        limited_context = context_window[-max_context_messages:] if len(context_window) > max_context_messages else context_window
        messages.extend(limited_context)

    # Add the current user prompt
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="gemini-2.5-flash",
        reasoning_effort='low',
        temperature=0.7,
        max_tokens=500,
        messages=messages
    )

    return response.choices[0].message