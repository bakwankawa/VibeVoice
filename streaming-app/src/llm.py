"""Azure OpenAI streaming client (singleton). Yields text deltas; system prompt enforces Bahasa Indonesia and plain text."""
import logging
from typing import Generator, List, Dict, Any

from openai import AzureOpenAI

from . import config

logger = logging.getLogger(__name__)

# Short prompt = fewer input tokens = slightly faster TTFT; same behavior.
_SYSTEM_PROMPT = "You are a helpful assistant. Respond only in Bahasa Indonesia, plain text only: no emojis, no bullets or decorative chars. Use letters, digits, and normal punctuation: . , ? ! : ; ( ) and quotes."

_client: AzureOpenAI | None = None


def get_client() -> AzureOpenAI:
    global _client
    if _client is None:
        _client = AzureOpenAI(
            api_key=config.azure_api_key,
            api_version=config.azure_api_version,
            azure_endpoint=config.azure_endpoint.rstrip("/") if config.azure_endpoint else None,
        )
    return _client


def stream_completion(user_content: str) -> Generator[str, None, None]:
    """Yield streaming text deltas (content only). Uses singleton client."""
    if not config.azure_endpoint or not config.azure_api_key:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set")
    client = get_client()
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    response = client.chat.completions.create(
        model=config.azure_deployment,
        messages=messages,
        stream=True,
        max_completion_tokens=16384,
    )
    for chunk in response:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        content = getattr(choice.delta, "content", None)
        if content:
            yield content
