"""Gemini API client for Memaar chatbot RAG replies."""

from __future__ import annotations

import os
import traceback
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)

MODEL_NAME = "gemini-2.5-flash-lite"
MAX_OUTPUT_TOKENS = 200
THINKING_BUDGET = 0  # disable extended "thinking" — this bot only needs quick factual answers

SYSTEM_INSTRUCTION = (
    "You are Memaar Real Estate Developers' (memaar.pk, Peshawar) assistant. "
    "Answer ONLY using the given context. If it's not in the context, say you "
    "don't have that info and suggest contacting 0331 6688889 or WhatsApp. "
    "Plain conversational text only — no markdown (no **, no ##, no bullet/numbered "
    "lists) — like a short WhatsApp message. Max 2-4 sentences unless the user asks "
    "for a detailed list or comparison."
)

FALLBACK_MESSAGE = (
    "Sorry, I'm having trouble right now. Please try again or contact us directly "
    "at 0331 6688889."
)

_client: genai.Client | None = None


def _get_client() -> genai.Client | None:
    global _client

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    if _client is None:
        _client = genai.Client(api_key=api_key)

    return _client


def _build_history_contents(chat_history: list) -> list[types.Content]:
    """Convert chat history into Gemini contents, starting with role 'user'."""
    contents: list[types.Content] = []

    for turn in chat_history:
        if not isinstance(turn, dict):
            continue

        role = str(turn.get("role", "")).strip().lower()
        text = str(turn.get("content", turn.get("text", ""))).strip()

        if role not in {"user", "model"} or not text:
            continue

        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=text)],
            )
        )

    if contents and contents[0].role != "user":
        while contents and contents[0].role != "user":
            contents.pop(0)

    normalized: list[types.Content] = []
    expected_role = "user"
    for item in contents:
        if item.role != expected_role:
            continue
        normalized.append(item)
        expected_role = "model" if expected_role == "user" else "user"

    return normalized


def _build_user_message_with_context(user_message: str, context_chunks: list[str]) -> str:
    cleaned_chunks = [chunk.strip() for chunk in context_chunks if chunk and chunk.strip()]

    if not cleaned_chunks:
        context_block = "No relevant context was found."
    else:
        context_block = "\n\n---\n\n".join(cleaned_chunks)

    return (
        "Use the following context from memaar.pk to answer the user's question.\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION:\n{user_message.strip()}"
    )


def generate_reply(
    user_message: str,
    chat_history: list,
    context_chunks: list[str],
) -> str:
    """
    Generate a Gemini reply using retrieved context and prior chat turns.

    chat_history items should look like:
        {"role": "user", "content": "..."}
        {"role": "model", "content": "..."}
    """
    user_message = (user_message or "").strip()
    if not user_message:
        return "Please send a message so I can help you."

    client = _get_client()
    if client is None:
        return FALLBACK_MESSAGE

    contents = _build_history_contents(chat_history)
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=_build_user_message_with_context(user_message, context_chunks)
                )
            ],
        )
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
            ),
        )

        text = (response.text or "").strip()
        return text or FALLBACK_MESSAGE

    except Exception as exc:
        print(f"[GEMINI ERROR] {exc!r}")
        traceback.print_exc()
        return FALLBACK_MESSAGE
