"""
Shared utilities for outsource Gym resource servers that connect to an
externally-hosted LLM judge via ``judge_server_url``.

Import these from new outsource ``app.py`` files instead of reimplementing them
locally.  The functions mirror the patterns in
``examples/custom_rewards/utils/llm_judge_utils.py`` and
``examples/custom_rewards/base_llm_judge.py``, but live inside the Gym tree so
they are importable by resource-server venvs.
"""

from __future__ import annotations

import asyncio
import random
from contextlib import nullcontext
from typing import Any, Optional
from urllib.parse import urlparse

import requests
import urllib3
from aiohttp import ClientConnectionError, ClientTimeout
from openai import BadRequestError

from nemo_gym.openai_utils import NeMoGymEasyInputMessage, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_utils import get_global_aiohttp_client


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


# ---------------------------------------------------------------------------
# Shared constants (match base_llm_judge.py)
# ---------------------------------------------------------------------------
_RETRYABLE_STATUS_CODES: set[int] = {429, 500, 502, 503, 504}
_MAX_RETRIES: int = 3
_REQUEST_TIMEOUT_SECONDS: int = 2767
_MODELS_FETCH_MAX_ATTEMPTS: int = 6
_MODELS_FETCH_TIMEOUT: int = 10

# Connection errors are retried without bound; print one warning every N retries.
_CONNECTION_RETRY_LOG_INTERVAL: int = 25


def _get_retry_delay(attempt: int) -> float:
    _RETRY_DELAY_BASE = 2.0
    _MAX_RETRY_DELAY = 26.7

    # Cap the exponent for numerical stability: connection retries are unbounded, so `attempt` can grow large.
    backoff = min(_MAX_RETRY_DELAY, _RETRY_DELAY_BASE * (2 ** min(attempt - 1, 10)))
    return random.random() * backoff  # way faster than random.uniform()


# ---------------------------------------------------------------------------
# URL normalisation
# ---------------------------------------------------------------------------
def _normalize_judge_server_url(judge_server_url: str, env_name: str = "") -> str:
    """Normalize a bare ``host:port`` (or full URL) to a ``scheme://netloc`` string.

    Accepts ``0.0.0.0:8000``, ``http://0.0.0.0:8000``,
    ``http://0.0.0.0:8000/extra/path`` (path is dropped).

    ``env_name`` is used only in error messages to identify the caller.
    """
    judge_server_url = judge_server_url.strip().strip("/")
    label = f"{env_name} config" if env_name else "config"
    if not judge_server_url:
        raise ValueError(f"{label} requires non-empty `judge_server_url`.")
    if "://" not in judge_server_url:
        judge_server_url = f"http://{judge_server_url}"
    parsed_url = urlparse(judge_server_url)
    if not parsed_url.scheme or not parsed_url.netloc:
        raise ValueError("Expected `judge_server_url` like '0.0.0.0:8000' or 'http://0.0.0.0:8000'.")
    return f"{parsed_url.scheme}://{parsed_url.netloc}"


# ---------------------------------------------------------------------------
# Model-list fetch (for startup validation)
# ---------------------------------------------------------------------------
def _fetch_models_json_once(server_url: str, api_key: Optional[str] = None) -> dict[str, Any]:
    """Fetch ``/v1/models`` once with retries. Returns the parsed JSON, or a
    ``{"status_code": [...], "text": [...]}`` failure record."""
    responses: dict[str, list] = {"status_code": [], "text": []}
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    attempt = 0
    while attempt < _MODELS_FETCH_MAX_ATTEMPTS:
        attempt += 1
        response = None
        try:
            response = requests.get(
                server_url,
                headers=headers,
                timeout=_MODELS_FETCH_TIMEOUT,
                stream=False,
                verify=False,
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Querying '{server_url}', attempt {attempt}/{_MODELS_FETCH_MAX_ATTEMPTS}: {type(e).__name__}: {e}")
        finally:
            responses["status_code"].append(response.status_code if response is not None else None)
            responses["text"].append(response.text if response is not None else None)
            if response is not None:
                response.close()
    return responses


# ---------------------------------------------------------------------------
# Message-format conversion (Responses → Chat Completions)
# ---------------------------------------------------------------------------
def _messages_to_chat_format(messages: list[NeMoGymEasyInputMessage]) -> list[dict[str, Any]]:
    """Convert NeMo-Gym easy input messages into OpenAI chat-completions ``messages``."""
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.content
        if isinstance(content, str):
            c = content
        elif isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    # Input text parts use type="input_text" (Responses API);
                    # be robust and key on the presence of a "text" field.
                    if "text" in part:
                        parts.append(str(part.get("text", "")))
                    elif "content" in part:
                        parts.append(str(part["content"]))
                else:
                    parts.append(str(part))
            c = "".join(parts)
        else:
            c = str(content)
        out.append({"role": m.role, "content": c})
    return out


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------
def _build_chat_completions_payload(
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming,
    messages: list[NeMoGymEasyInputMessage],
    judge_model: str,
    extra_body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the JSON body for a ``/v1/chat/completions`` judge request.

    ``max_output_tokens`` (Responses-API naming) is mapped to ``max_tokens``.

    Args:
        judge_responses_create_params: Base sampling parameters for the judge.
        messages: Messages to send to the judge.
        judge_model: Model name sent as ``model``.
        extra_body: Extra request-body fields (e.g. ``reasoning_effort``,
            ``chat_template_kwargs``) forwarded as-is to the judge server.
            Fields built from the other arguments take precedence on key
            conflicts.

    Returns:
        The JSON-serialisable request body.
    """
    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": _messages_to_chat_format(messages),
        "stream": False,
    }
    if judge_responses_create_params.temperature is not None:
        payload["temperature"] = judge_responses_create_params.temperature
    if judge_responses_create_params.top_p is not None:
        payload["top_p"] = judge_responses_create_params.top_p
    if judge_responses_create_params.max_output_tokens is not None:
        payload["max_tokens"] = judge_responses_create_params.max_output_tokens
    if extra_body is not None:
        # Same precedence as responses_api_models/vllm_model: explicit fields win over extra_body.
        payload = extra_body | payload
    return payload


# ---------------------------------------------------------------------------
# Response-text extraction
# ---------------------------------------------------------------------------
def _extract_chat_completion_text(response_json: dict[str, Any]) -> str:
    """Extract the judge output text from a chat-completions response JSON."""
    choices = response_json.get("choices", [])
    if not choices:
        return ""
    first_choice = choices[0]
    message = first_choice.get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(content).strip()


# ---------------------------------------------------------------------------
# Startup endpoint validation
# ---------------------------------------------------------------------------
def _validate_and_setup_judge_endpoint(
    env_name: str,
    judge_server_url: str,
    judge_model: str,
    api_key: Optional[str] = None,
) -> str:
    """Normalize ``judge_server_url``, validate ``judge_model`` against
    ``/v1/models``, print confirmation, and return the normalized URL.

    Raises ``ValueError`` if the model is not available.
    """
    normalized = _normalize_judge_server_url(judge_server_url, env_name=env_name)
    models_url = f"{normalized}/v1/models"
    models_response = _fetch_models_json_once(models_url, api_key=api_key)
    if "status_code" in models_response:
        raise ValueError(f"Could not query '{models_url}'. Query attempt(s) returned: {models_response}")
    available_models = [model.get("id", "") for model in models_response.get("data", [])]
    if judge_model not in available_models:
        raise ValueError(
            f"Judge model '{judge_model}' NOT found on server '{normalized}'. Available models: {available_models}"
        )
    print(
        f"{env_name}: judge_server_url='{normalized}', judge_model='{judge_model}' "
        f"validated against /v1/models ({len(available_models)} model(s) available)."
    )
    return normalized


# ---------------------------------------------------------------------------
# Chat-completions POST with retry
# ---------------------------------------------------------------------------
_CONTEXT_LENGTH_ERROR_MESSAGE = "Please reduce the length of the input prompt or the number of requested output tokens"


async def _post_chat_completions(
    env_name: str,
    chat_completions_url: str,
    payload: dict[str, Any],
    max_retries: int = _MAX_RETRIES,
    raise_on_context_length_error: bool = False,
    semaphore: Optional[asyncio.Semaphore] = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """POST a chat-completions request to the external judge with retry on 429/5xx.

    ``semaphore`` bounds the number of simultaneous requests; further callers
    queue without bound. Connection-class failures (disconnects, resets,
    connection timeouts) are retried indefinitely with jittered exponential
    backoff, independently of ``max_retries``, so a slow judge is waited on
    instead of degraded to default scores.

    Returns the parsed JSON response, or ``{}`` on exhaustion.
    """
    client = get_global_aiohttp_client()
    # No total timeout: queueing behind the semaphore and slow judge responses
    # must not expire the request. `sock_read` still guards a dead connection.
    timeout = ClientTimeout(total=None, sock_read=_REQUEST_TIMEOUT_SECONDS)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    attempt = 0
    connection_attempt = 0
    while attempt < max_retries:
        attempt += 1
        try:
            async with semaphore if semaphore is not None else nullcontext():
                async with client.post(
                    chat_completions_url, json=payload, headers=headers, timeout=timeout, ssl=False
                ) as response:
                    if response.status in _RETRYABLE_STATUS_CODES:
                        retry_delay = _get_retry_delay(attempt)
                        body = await response.text()
                        print(
                            f"[WARNING] {env_name} at {attempt=}/{max_retries}: judge request "
                            f"returned status code ({response.status}) with body ({body[:300]}); "
                            f"retrying in {retry_delay}s..."
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    if response.status >= 400:
                        body = await response.text()
                        raise ValueError(
                            f"judge request failed with non-retryable status {response.status}: {body[:500]}"
                        )
                    return await response.json()

        except ClientConnectionError as exc:
            # Server disconnects / resets / connection timeouts are expected while
            # the judge is slow; retry without consuming the bounded attempt budget.
            connection_attempt += 1
            retry_delay = _get_retry_delay(connection_attempt)
            if connection_attempt == 1 or connection_attempt % _CONNECTION_RETRY_LOG_INTERVAL == 0:
                print(
                    f"[WARNING] {env_name}: judge connection error (most likely due to slow judge server)"
                    f"({type(exc).__name__}: {exc!r}); retry {connection_attempt} in {retry_delay:.1f}s..."
                )
            await asyncio.sleep(retry_delay)
            attempt -= 1

        except (asyncio.TimeoutError, TimeoutError) as exc:
            retry_delay = _get_retry_delay(attempt)
            print(
                f"[WARNING] {env_name} at {attempt=}/{max_retries}: "
                f"judge request timed out after {_REQUEST_TIMEOUT_SECONDS}s"
                f"retrying in {retry_delay}s..."
            )

            if attempt >= max_retries:
                raise TimeoutError(
                    f"Judge request timed out after {max_retries} attempts ({_REQUEST_TIMEOUT_SECONDS}s per attempt)"
                ) from exc

            await asyncio.sleep(retry_delay)

        except Exception as exc:
            if _CONTEXT_LENGTH_ERROR_MESSAGE in str(exc):
                # don't bother retrying, the hosted judge cannot handle it.
                if raise_on_context_length_error:
                    raise BadRequestError from exc
                return {}
            retry_delay = _get_retry_delay(attempt)
            print(
                f"[WARNING] {env_name} at {attempt=}/{max_retries}: judge request failed "
                f"with error {type(exc).__name__}: {exc!r}; "
                f"retrying in {retry_delay}s..."
            )
            await asyncio.sleep(retry_delay)
    print(
        f"[WARNING] {env_name} at {attempt=}/{max_retries}: Maximum _post_chat_completions retries reached; "
        "returning empty judge response (verdict should default to NOT EQUAL / NO / score 0.0)."
    )
    return {}
