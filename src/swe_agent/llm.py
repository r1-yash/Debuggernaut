"""Provider-neutral LLM clients and per-run usage accounting."""

from __future__ import annotations

import contextvars
import inspect
import json
import os
import random
import re
import time
import types as stdlib_types
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable, Mapping, Union, get_args, get_origin, get_type_hints
from urllib.parse import urlparse

from google.genai import types
from pydantic import BaseModel, ValidationError

from swe_agent.token_count import count_input_tokens, is_deepseek_v41_flash


QWEN_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TOKENHARBOR_BASE_URL = "https://tokenharbor.ai/v1"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_QWEN_MODEL = "qwen/qwen3-coder:free"
DEFAULT_TOKENHARBOR_MODEL = "deepseek-v4.1-flash:free"
DEFAULT_MAX_RETRIES = 6
DEFAULT_MAX_RETRY_AFTER_SECONDS = 60.0
DEFAULT_EXPLORATION_ROUNDS = 10
_FINAL_ROUND_INSTRUCTION = (
    "The exploration budget is exhausted. Do not call any more tools. "
    "Answer now using only what you have already learned: name the root cause, "
    "the file to change, and the fix."
)
_ANSWER_ONLY_RETRY_INSTRUCTION = (
    "Tools are no longer available. Return only your final answer as plain "
    "text, using only what you have already learned."
)
_NO_PROGRESS_INSTRUCTION = (
    "You returned neither a tool call nor a final answer. Continue the "
    "investigation with a tool, or answer now using only what you have "
    "already learned."
)
_TEXT_JSON_FALLBACK_INSTRUCTION = (
    "Return only one valid JSON object. Do not wrap it in Markdown fences, "
    "and do not add any text before or after the JSON."
)
_TEXT_JSON_FALLBACK = "text_mode_with_json_instruction"
# The official DeepSeek V4.1 prompt template turns
# ``response_format={"type": "json_object"}`` into the sentence "You MUST
# strictly adhere to the following schema to reply: {"type": "json_object"}".
# The model can obey that literally and answer {"type": "json_object"}, so fix
# proposals, which need a specific shape, send their own schema instead.
# Diagnosis keeps JSON mode; its two-key replies have not shown the problem.
_SCHEMA_IN_PROMPT_PURPOSES = frozenset({"fix_generation", "fix_generation_repair"})
CUT_OFF_FINISH_REASONS = frozenset({"length", "max_tokens"})


def _usable_final_text(message: Any) -> tuple[str | None, str]:
    """Return final answer text, or a specific reason the message has none."""
    content = getattr(message, "content", None)
    calls = list(getattr(message, "tool_calls", None) or [])
    if content is None:
        if calls:
            return None, f"returned {len(calls)} tool call(s) and no answer text"
        return None, "returned no answer text"
    if not isinstance(content, str):
        return None, (
            f"returned unparseable answer content of type {type(content).__name__}"
        )
    if not content.strip():
        if calls:
            return None, f"returned {len(calls)} tool call(s) and empty answer text"
        return None, "returned empty answer text"
    return content, ""


class ProviderUnavailable(RuntimeError):
    """The configured provider cannot perform a required operation."""


class ProviderPreflightError(ProviderUnavailable):
    """The provider failed the capability check that runs before any entry.

    The exception subclass names the cause, and ``status_code`` carries the
    HTTP status the provider reported, when there was one.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderAuthError(ProviderPreflightError):
    """The provider rejected the API key (HTTP 401 or 403)."""


class ProviderHTTPError(ProviderPreflightError):
    """The provider answered the preflight request with a non-success status."""


class ProviderTimeoutError(ProviderPreflightError):
    """The provider did not answer the preflight request in time."""


class ProviderNetworkError(ProviderPreflightError):
    """The preflight request could not reach the provider."""


class ProviderToolCallError(ProviderPreflightError):
    """The provider answered but did not produce a usable tool call."""


class ContextTooLarge(RuntimeError):
    """A request exceeded the configured conservative input-token limit."""


class MalformedProviderResponse(ValueError):
    """The API accepted a request but the model returned unusable output."""


class ProviderInvalidRequest(RuntimeError):
    """The provider rejected a request as invalid without naming a missing feature."""


class ProviderFeatureUnavailable(ProviderUnavailable):
    """The provider explicitly rejected one required request feature."""

    def __init__(
        self,
        message: str,
        *,
        feature: str,
        confirmed_unsupported: bool,
        reason: str,
    ) -> None:
        super().__init__(message)
        self.feature = feature
        self.confirmed_unsupported = confirmed_unsupported
        self.reason = reason


class ProviderCompatibilityError(ProviderUnavailable):
    """A feature rejection was followed by a failed compatibility fallback."""

    def __init__(
        self,
        message: str,
        *,
        feature: str,
        original_error: Exception | None,
        fallback_error: Exception,
    ) -> None:
        super().__init__(message)
        self.feature = feature
        self.original_error = original_error
        self.fallback_error = fallback_error


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert common Python type annotations to JSON Schema for Qwen tools."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is list:
        return {"type": "array", "items": {}}
    if annotation is dict:
        return {"type": "object", "additionalProperties": {}}
    if annotation is type(None):
        return {"type": "null"}

    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is list:
        return {
            "type": "array",
            "items": _annotation_to_json_schema(arguments[0]) if arguments else {},
        }
    if origin is dict:
        return {
            "type": "object",
            "additionalProperties": (
                _annotation_to_json_schema(arguments[1]) if len(arguments) > 1 else {}
            ),
        }
    if origin in (Union, stdlib_types.UnionType):
        return {"anyOf": [_annotation_to_json_schema(argument) for argument in arguments]}
    return {}


def _qwen_tool_schema(tool: Callable[..., Any]) -> dict[str, Any]:
    """Return an OpenAI-compatible function-tool schema for a Python callable."""
    signature = inspect.signature(tool)
    try:
        annotations = get_type_hints(tool)
    except (NameError, TypeError):
        annotations = {}
    parameters_by_name = {
        name: parameter
        for name, parameter in signature.parameters.items()
        # Underscore-prefixed parameters are internal tuning knobs, not part
        # of the tool surface the model may call.
        if not name.startswith("_")
        and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    properties = {
        name: _annotation_to_json_schema(annotations.get(name, parameter.annotation))
        for name, parameter in parameters_by_name.items()
    }
    required = [
        name for name, parameter in parameters_by_name.items()
        if parameter.default is parameter.empty
    ]
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {
            "name": tool.__name__,
            "description": tool.__doc__ or "",
            "parameters": parameters,
        },
    }


@dataclass
class ProviderCapabilities:
    """Lightweight, evidence-based capabilities for one configured provider.

    Every feature starts unknown. A successful request or an explicit provider
    rejection updates only the feature it actually exercised.
    """

    text: bool | None = None
    json_mode: bool | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    evidence: dict[str, str] = field(default_factory=dict)

    def observe(self, feature: str, supported: bool, evidence: str) -> None:
        """Record one capability observation without inferring other features."""
        setattr(self, feature, supported)
        self.evidence[feature] = evidence


class LLMUsage(BaseModel):
    """Token usage returned by a provider, or ``None`` when unavailable."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class LLMCall(BaseModel):
    """One requested provider operation in a Debuggernaut run."""

    provider: str
    model: str
    attempt: int | None
    call_number: int
    purpose: str
    timestamp: datetime
    success: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_seconds: float | None = None
    estimated_input_tokens: int | None = None
    input_token_limit: int | None = None
    input_token_count_method: str | None = None
    input_token_count_reason: str | None = None
    request_config: dict[str, Any] | None = None
    http_status: int | None = None
    error: dict[str, Any] | None = None
    compatibility: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    finish_reason: str | None = None


class UsageTracker:
    """Owns call numbering and aggregates provider-normalized usage."""

    def __init__(self) -> None:
        self.calls: list[LLMCall] = []
        self.attempt: int | None = None

    def set_attempt(self, attempt: int) -> None:
        self.attempt = attempt

    def record(
        self, provider: str, model: str, purpose: str, response: Any = None,
        *, success: bool, latency_seconds: float | None = None,
        estimated_input_tokens: int | None = None,
        input_token_limit: int | None = None,
        input_token_count_method: str | None = None,
        input_token_count_reason: str | None = None,
        request_config: dict[str, Any] | None = None,
        http_status: int | None = None,
        error: dict[str, Any] | None = None,
        compatibility: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> None:
        usage = normalize_usage(response)
        self.calls.append(LLMCall(
            provider=provider, model=model, attempt=self.attempt,
            call_number=len(self.calls) + 1, purpose=purpose,
            timestamp=datetime.now(UTC), success=success,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens, latency_seconds=latency_seconds,
            estimated_input_tokens=estimated_input_tokens,
            input_token_limit=input_token_limit,
            input_token_count_method=input_token_count_method,
            input_token_count_reason=input_token_count_reason,
            request_config=request_config,
            http_status=http_status,
            error=error,
            compatibility=compatibility,
            validation=validation,
            finish_reason=finish_reason(response),
        ))

    def annotate(
        self,
        call_number: int,
        *,
        compatibility: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> None:
        """Attach compatibility or validation details to an existing call."""
        for call in reversed(self.calls):
            if call.call_number != call_number:
                continue
            if compatibility:
                call.compatibility = {
                    **(call.compatibility or {}), **compatibility
                }
            if validation:
                call.validation = validation
            return

    def totals(self) -> LLMUsage:
        def total(field: str) -> int | None:
            values = [getattr(call, field) for call in self.calls]
            return sum(values) if values and all(value is not None for value in values) else None
        return LLMUsage(input_tokens=total("input_tokens"), output_tokens=total("output_tokens"), total_tokens=total("total_tokens"))


def normalize_usage(response: Any) -> LLMUsage:
    """Read supported provider usage fields without estimating absent values."""
    usage = getattr(response, "usage_metadata", None) or getattr(response, "usage", None)
    if usage is None:
        return LLMUsage()
    def value(*names: str) -> int | None:
        for name in names:
            candidate = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                return candidate
        return None
    return LLMUsage(
        input_tokens=value("prompt_token_count", "input_tokens", "prompt_tokens"),
        output_tokens=value("candidates_token_count", "output_tokens", "completion_tokens"),
        total_tokens=value("total_token_count", "total_tokens"),
    )


def finish_reason(response: Any) -> str | None:
    """Return the provider's lowercase stop reason, when it reported one."""
    for name in ("choices", "candidates"):
        items = getattr(response, name, None)
        if isinstance(items, (list, tuple)) and items:
            reason = getattr(items[0], "finish_reason", None)
            reason = getattr(reason, "value", reason)
            if isinstance(reason, str) and reason:
                return reason.lower()
    return None


def reply_was_cut_off(response: Any) -> bool:
    """Return whether the output-token limit ended the reply."""
    return finish_reason(response) in CUT_OFF_FINISH_REASONS


def _tool_result_text(result: Any) -> str:
    """Render a tool result for the model without escaping source text.

    JSON-encoding source doubles backslashes and escapes quotes and newlines.
    An edit has to repeat that source exactly, so text is sent unchanged.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list) and result and all(
        isinstance(item, str) for item in result
    ):
        return "\n".join(result)
    return json.dumps(result, ensure_ascii=False)


_ACTIVE_TRACKER: contextvars.ContextVar[UsageTracker | None] = contextvars.ContextVar("usage_tracker", default=None)


class usage_run:
    """Context manager that makes one tracker available to wrapped raw clients."""
    def __init__(self, tracker: UsageTracker) -> None:
        self.tracker = tracker
        self.token: contextvars.Token[UsageTracker | None] | None = None
    def __enter__(self) -> UsageTracker:
        self.token = _ACTIVE_TRACKER.set(self.tracker)
        return self.tracker
    def __exit__(self, *args: Any) -> None:
        assert self.token is not None
        _ACTIVE_TRACKER.reset(self.token)


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    base_url: str | None = None
    max_input_tokens: int | None = None
    max_retries: int = DEFAULT_MAX_RETRIES
    max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS

    @classmethod
    def from_environment(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_input_tokens: int | None = None,
        max_retries: int | None = None,
        max_retry_after_seconds: float | None = None,
    ) -> "LLMSettings":
        resolved_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        if resolved_provider not in {"gemini", "qwen", "tokenharbor"}:
            raise ValueError("LLM_PROVIDER must be 'gemini', 'qwen', or 'tokenharbor'.")
        defaults = {
            "gemini": DEFAULT_GEMINI_MODEL,
            "qwen": DEFAULT_QWEN_MODEL,
            "tokenharbor": DEFAULT_TOKENHARBOR_MODEL,
        }
        prefix = resolved_provider.upper()
        resolved_model = model or os.getenv("LLM_MODEL") or os.getenv(f"{prefix}_MODEL") or defaults[resolved_provider]
        resolved_url = base_url or os.getenv(f"{prefix}_BASE_URL")
        if resolved_provider == "qwen":
            resolved_url = resolved_url or QWEN_OPENROUTER_BASE_URL
        if resolved_provider == "tokenharbor":
            resolved_url = resolved_url or TOKENHARBOR_BASE_URL
            resolved_limit = max_input_tokens
            if resolved_limit is None and os.getenv("TOKENHARBOR_MAX_INPUT_TOKENS"):
                resolved_limit = int(os.environ["TOKENHARBOR_MAX_INPUT_TOKENS"])
            if resolved_limit is None:
                raise ValueError("Token Harbor requires --max-input-tokens or TOKENHARBOR_MAX_INPUT_TOKENS.")
        else:
            resolved_limit = max_input_tokens
        resolved_retries = max_retries if max_retries is not None else int(os.getenv(f"{prefix}_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        if resolved_retries < 0:
            raise ValueError("max_retries must not be negative.")
        resolved_retry_after = (
            max_retry_after_seconds
            if max_retry_after_seconds is not None
            else float(os.getenv(f"{prefix}_MAX_RETRY_AFTER_SECONDS", str(DEFAULT_MAX_RETRY_AFTER_SECONDS)))
        )
        if resolved_retry_after <= 0:
            raise ValueError("max_retry_after_seconds must be positive.")
        return cls(resolved_provider, resolved_model.strip(), resolved_url, resolved_limit, resolved_retries, resolved_retry_after)


class LLMProvider:
    provider: str
    model: str
    def explore(
        self, system_instruction: str, prompt: str, tools: list[Callable[..., Any]]
    ) -> tuple[Any, Any, int]: ...
    def structured(self, system_instruction: str, contents: Any, schema: type[BaseModel], purpose: str) -> Any: ...
    def preflight(self) -> None: ...


class GeminiProvider(LLMProvider):
    provider = "gemini"
    def __init__(self, client: Any, model: str = DEFAULT_GEMINI_MODEL) -> None:
        self.client, self.model = client, model
    def _call(self, purpose: str, operation: Callable[[], Any]) -> Any:
        started = time.monotonic()
        try:
            response = operation()
        except Exception:
            _record(self.provider, self.model, purpose, success=False, latency_seconds=time.monotonic() - started)
            raise
        _record(self.provider, self.model, purpose, response, success=True, latency_seconds=time.monotonic() - started)
        return response
    def explore(
        self, system_instruction: str, prompt: str, tools: list[Callable[..., Any]]
    ) -> tuple[Any, Any, int]:
        chat = self.client.chats.create(model=self.model, config=types.GenerateContentConfig(
            system_instruction=system_instruction, tools=tools,
            # The SDK runs the tool rounds internally, so the budget is a
            # remote-call cap rather than a loop this adapter can force.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=DEFAULT_EXPLORATION_ROUNDS
            ),
        ))
        response = self._call("exploration", lambda: chat.send_message(prompt))
        history = chat.get_history() if hasattr(chat, "get_history") else []
        rounds_used = sum(
            1 for content in history if getattr(content, "role", None) == "model"
        )
        return chat, response, max(1, rounds_used)
    def structured(self, system_instruction: str, contents: Any, schema: type[BaseModel], purpose: str) -> Any:
        return self._call(purpose, lambda: self.client.models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_instruction, response_mime_type="application/json", response_schema=schema),
        ))

    def preflight(self) -> None:
        return None


def _response_status(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _error_label(error: Exception) -> str:
    """Name an error and its HTTP status without including its message."""
    status = _response_status(error)
    name = type(error).__name__
    return f"{name} HTTP {status}" if status is not None else name


def _response_headers(error: Exception) -> Mapping[str, str]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None) or {}
    return headers if isinstance(headers, Mapping) else {}


def _response_body(error: Exception) -> str | None:
    """Return the provider's error body text, when the client exposed one."""
    body = getattr(error, "body", None)
    if body is None:
        body = getattr(getattr(error, "response", None), "text", None)
    if isinstance(body, Mapping):
        try:
            body = json.dumps(body, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return None
    if isinstance(body, str) and body.strip():
        return body.strip()
    return None


_ERROR_TEXT_MAX_CHARS = 2_000
_ERROR_COLLECTION_MAX_ITEMS = 20
_ERROR_VALUE_MAX_DEPTH = 5


def _cap_text(text: str, limit: int) -> str:
    """Bound diagnostic text without changing shorter messages."""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _redact_text(text: str, api_key: str | None = None) -> str:
    """Remove configured keys and common credential forms from diagnostic text."""
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(
        r"(?i)(authorization\s*[:=]\s*)(?:[A-Za-z][A-Za-z0-9_-]*\s+)?[^\s,;]+",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+",
        "Bearer [REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)([\"']?(?:api[-_]?key|access[-_]?token|refresh[-_]?token|"
        r"secret|password|cookie)[\"']?\s*[:=]\s*[\"']?)"
        r"([^\s,;\"'}]+)",
        r"\1[REDACTED]",
        text,
    )
    return text


_SENSITIVE_ERROR_KEY = re.compile(
    r"(?i)(api[-_]?key|authorization|access[-_]?token|refresh[-_]?token|"
    r"secret|password|cookie)"
)


def _redact_value(value: Any, redact: Callable[[str], str]) -> Any:
    """Recursively redact string values in a provider's structured error body."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in list(value.items())[:_ERROR_COLLECTION_MAX_ITEMS]:
            key_text = str(key)
            if _SENSITIVE_ERROR_KEY.search(key_text):
                redacted[key_text] = "[REDACTED]"
            else:
                redacted[key_text] = _redact_value(item, redact)
        return redacted
    if isinstance(value, (list, tuple)):
        return [
            _redact_value(item, redact)
            for item in list(value)[:_ERROR_COLLECTION_MAX_ITEMS]
        ]
    return value


def _bounded_error_value(value: Any, depth: int = 0) -> Any:
    """Keep provider error structures useful without allowing unbounded logs."""
    if isinstance(value, str):
        return _cap_text(value, _ERROR_TEXT_MAX_CHARS)
    if depth >= _ERROR_VALUE_MAX_DEPTH:
        return _cap_text(str(value), _ERROR_TEXT_MAX_CHARS)
    if isinstance(value, Mapping):
        return {
            str(key): _bounded_error_value(item, depth + 1)
            for key, item in list(value.items())[:_ERROR_COLLECTION_MAX_ITEMS]
        }
    if isinstance(value, (list, tuple)):
        return [
            _bounded_error_value(item, depth + 1)
            for item in list(value)[:_ERROR_COLLECTION_MAX_ITEMS]
        ]
    return value


def _error_text(error: Exception) -> str:
    """Combine the exception text with the provider's answer body."""
    parts = [str(error).strip()]
    body = _response_body(error)
    if body:
        parts.append(body)
    return "\n".join(part for part in parts if part)


def _structured_provider_body(
    error: Exception, redact: Callable[[str], str]
) -> Any:
    """Return a redacted, structured provider body when the client exposed one."""
    body = _response_body(error)
    if body is None:
        return None
    try:
        parsed: Any = json.loads(body)
    except (TypeError, ValueError):
        parsed = body
    return _bounded_error_value(_redact_value(parsed, redact))


def _error_details(
    error: Exception, redact: Callable[[str], str]
) -> dict[str, Any]:
    """Build safe per-call error diagnostics without headers or request content."""
    details: dict[str, Any] = {"type": type(error).__name__}
    status = _response_status(error)
    if status is not None:
        details["status"] = status
    message = str(error).strip()
    if message:
        details["message"] = _cap_text(redact(message), _ERROR_TEXT_MAX_CHARS)
    body = _structured_provider_body(error, redact)
    if body is not None:
        details["provider_body"] = body
    return details


def _request_config(kwargs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Summarize the outgoing request shape without prompts or file contents."""
    config: dict[str, Any] = {}
    messages = kwargs.get("messages")
    if isinstance(messages, (list, tuple)):
        config["message_count"] = len(messages)
        roles = [
            message.get("role")
            for message in messages
            if isinstance(message, Mapping)
        ]
        if roles:
            config["message_roles"] = roles
    tools = kwargs.get("tools")
    if isinstance(tools, (list, tuple)):
        names: list[str] = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, Mapping) else None
            name = function.get("name") if isinstance(function, Mapping) else None
            if isinstance(name, str):
                names.append(name)
        config["tool_names"] = names
    for key in (
        "tool_choice",
        "response_format",
        "temperature",
        "max_tokens",
        "top_p",
        "stream",
        "n",
        "seed",
        "stop",
    ):
        if key in kwargs and kwargs[key] is not None:
            config[key] = kwargs[key]
    return config or None


def _last_call_number() -> int | None:
    """Return the most recently recorded call number, if a tracker is active."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is None or not tracker.calls:
        return None
    return tracker.calls[-1].call_number


def _annotate_call(
    call_number: int | None,
    *,
    compatibility: dict[str, Any] | None = None,
    validation: dict[str, Any] | None = None,
) -> None:
    """Attach follow-up diagnostics to a recorded call when one exists."""
    if call_number is None:
        return
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.annotate(
            call_number, compatibility=compatibility, validation=validation
        )


def _json_fallback_instruction(schema: type[BaseModel]) -> str:
    """Ask for JSON text and include the caller's schema when one is available."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        try:
            schema_text = json.dumps(
                schema.model_json_schema(),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except Exception:
            schema_text = ""
        if schema_text:
            return (
                f"{_TEXT_JSON_FALLBACK_INSTRUCTION} It must match this JSON "
                f"Schema: {_cap_text(schema_text, 4_000)}"
            )
    return _TEXT_JSON_FALLBACK_INSTRUCTION


def _validation_error_summary(error: Exception) -> str:
    """Describe a schema failure without embedding the rejected model output."""
    if isinstance(error, ValidationError):
        parts: list[str] = []
        for detail in error.errors(include_input=False, include_url=False):
            location = ".".join(str(part) for part in detail.get("loc", ()))
            message = str(detail.get("msg", "invalid value"))
            parts.append(f"{location}: {message}" if location else message)
        if parts:
            return "; ".join(parts)
    return str(error)


def _validation_details(
    response: Any,
    schema: type[BaseModel],
    redact: Callable[[str], str],
) -> dict[str, Any] | None:
    """Describe whether a fallback response satisfies the caller's schema."""
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        return None
    from swe_agent.agent.structured import parse_structured_response

    try:
        parse_structured_response(response, schema)
    except Exception as error:
        summary = _validation_error_summary(error).strip() or type(error).__name__
        return {
            "schema": schema.__name__,
            "outcome": "invalid",
            "error_type": type(error).__name__,
            "error": _cap_text(redact(summary), 500),
        }
    return {"schema": schema.__name__, "outcome": "valid"}


def _annotate_provider_error(
    replacement: Exception,
    original: Exception,
    redact: Callable[[str], str] | None = None,
) -> Exception:
    """Copy the provider's HTTP status and answer body onto a translated error.

    Only the status and body are copied, never request headers or the API key,
    and the body is redacted before it is stored.
    """
    status = _response_status(original)
    if status is not None:
        replacement.status_code = status
    body = _response_body(original)
    if body:
        replacement.provider_body = redact(body) if redact is not None else body
    return replacement


def _retry_after_seconds(error: Exception) -> float | None:
    value = _response_headers(error).get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


_JSON_FEATURE_TERMS = (
    "response_format",
    "json mode",
    "json_object",
    "json output",
    "json schema",
    "structured output",
)
_TOOL_FEATURE_TERMS = (
    "tool_choice",
    "function calling",
    "functions",
    "tools",
    "tool",
)
_UNSUPPORTED_TERMS = (
    "not supported",
    "unsupported",
    "does not support",
    "doesn't support",
    "isn't supported",
    "aren't supported",
    "not available",
    "unrecognized",
    "unknown parameter",
    "not implemented",
    "not allowed",
)
_JSON_PROMPT_REQUIREMENT_TERMS = (
    "must contain the word 'json'",
    'must contain the word "json"',
    "must contain the word json",
)


@dataclass(frozen=True)
class _FeatureRejection:
    """A request-specific feature rejection established by provider details."""

    feature: str
    confirmed_unsupported: bool
    reason: str


def _feature_rejection(
    error: Exception, *, json_mode: bool, tool_calling: bool
) -> _FeatureRejection | None:
    """Return the specific requested feature a 400 explicitly rejected.

    A generic invalid-request answer is not enough: the provider must mention
    a feature that this request actually used, plus an explicit
    unsupported/unrecognized marker. If both requested features are named, the
    answer is treated as ambiguous so no unsafe fallback is attempted.
    """
    if _response_status(error) != 400:
        return None
    detail = _error_text(error).lower()
    names_json = any(term in detail for term in _JSON_FEATURE_TERMS)
    names_tools = any(term in detail for term in _TOOL_FEATURE_TERMS)
    if json_mode and any(
        term in detail for term in _JSON_PROMPT_REQUIREMENT_TERMS
    ):
        return _FeatureRejection(
            "json_mode",
            False,
            "The provider requires the word 'json' in the prompt for JSON mode.",
        )
    if not any(marker in detail for marker in _UNSUPPORTED_TERMS):
        return None
    if json_mode and tool_calling and names_json and names_tools:
        return _FeatureRejection(
            "ambiguous",
            True,
            "The provider rejected multiple requested features without "
            "identifying which one.",
        )
    if json_mode and names_json:
        return _FeatureRejection(
            "json_mode",
            True,
            "The provider explicitly rejected JSON mode.",
        )
    if tool_calling and names_tools:
        return _FeatureRejection(
            "tool_calling",
            True,
            "The provider explicitly rejected tool calling.",
        )
    return None


def _is_transport_error(error: Exception) -> bool:
    """Return whether an exception is a connection or timeout failure."""
    return isinstance(error, (ConnectionError, TimeoutError, OSError)) or type(error).__name__ in {
        "APIConnectionError", "APITimeoutError", "ConnectTimeout", "ReadTimeout",
    }


def _is_timeout_error(error: Exception) -> bool:
    """Return whether an exception reports a request timeout."""
    return isinstance(error, TimeoutError) or type(error).__name__ in {
        "APITimeoutError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
    }


def _translate_error(
    original: Exception,
    replacement: Exception,
    translator: Callable[[Exception, Exception], Exception] | None,
) -> Exception:
    """Return the caller's translation of a failed request, when one is set."""
    return translator(original, replacement) if translator is not None else replacement


_PREFLIGHT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Report that the provider is reachable.",
        "parameters": {"type": "object", "properties": {}},
    },
}


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI chat-completions adapter shared by Qwen and Token Harbor."""

    display_name = "Provider"

    def __init__(
        self, provider: str, model: str, api_key: str, base_url: str,
        *, max_input_tokens: int | None = None, max_retries: int = DEFAULT_MAX_RETRIES,
        max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
        exploration_rounds: int = DEFAULT_EXPLORATION_ROUNDS,
    ) -> None:
        from openai import OpenAI
        if exploration_rounds < 1:
            raise ValueError("exploration_rounds must be at least 1.")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self._api_key = api_key
        self.provider = provider
        self.model = model
        self.base_url_host = urlparse(base_url).hostname or ""
        self.max_input_tokens = max_input_tokens
        self.exploration_rounds = exploration_rounds
        self.max_retries = max_retries
        if max_retry_after_seconds <= 0:
            raise ValueError("max_retry_after_seconds must be positive.")
        self.max_retry_after_seconds = max_retry_after_seconds
        self._sleep = sleep
        self._random = random_value
        self.capabilities = ProviderCapabilities()

    def _observe_success(
        self, kwargs: Mapping[str, Any], response: Any
    ) -> None:
        """Record only capabilities that this successful response exercised."""
        choices = getattr(response, "choices", None)
        message = None
        if isinstance(choices, (list, tuple)) and choices:
            message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            self.capabilities.observe(
                "text", True, "A chat completion returned text."
            )
        if kwargs.get("response_format") is not None:
            self.capabilities.observe(
                "json_mode", True, "The provider accepted JSON mode."
            )
            self.capabilities.observe(
                "structured_output",
                True,
                "The provider returned structured JSON content.",
            )
        if kwargs.get("tools") and getattr(message, "tool_calls", None):
            self.capabilities.observe(
                "tool_calling",
                True,
                "A chat completion returned a tool call.",
            )

    def _call(
        self,
        purpose: str,
        *,
        error_translator: Callable[[Exception, Exception], Exception] | None = None,
        compatibility: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        request_config = _request_config(kwargs)
        json_mode_requested = kwargs.get("response_format") is not None
        tool_calling_requested = bool(kwargs.get("tools"))
        count = count_input_tokens(
            {"model": self.model, **kwargs}, provider=self.provider, model=self.model
        )
        count_reason = getattr(count, "reason", None)
        if self.max_input_tokens is not None and count.tokens > self.max_input_tokens:
            _record(
                self.provider, self.model, purpose, success=False,
                latency_seconds=0.0, estimated_input_tokens=count.tokens,
                input_token_limit=self.max_input_tokens,
                input_token_count_method=count.method,
                input_token_count_reason=count_reason,
                request_config=request_config,
                compatibility=compatibility,
            )
            position = "Input" if count.exact else "Estimated input"
            raise ContextTooLarge(
                f"{position} {count.tokens} tokens ({count.method}) exceeds "
                f"configured limit {self.max_input_tokens}."
            )
        started = time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(model=self.model, **kwargs)
            except Exception as error:
                original = error
                status = _response_status(original)
                error_details = _error_details(original, self._redact)
                retryable = (
                    status is None and _is_transport_error(original)
                ) or status == 429 or (status is not None and 500 <= status < 600)
                rejection = _feature_rejection(
                    original,
                    json_mode=json_mode_requested,
                    tool_calling=tool_calling_requested,
                )
                if rejection is not None:
                    if (
                        rejection.confirmed_unsupported
                        and rejection.feature in {"json_mode", "tool_calling"}
                    ):
                        self.capabilities.observe(
                            rejection.feature, False, rejection.reason
                        )
                        if rejection.feature == "json_mode":
                            self.capabilities.observe(
                                "structured_output",
                                False,
                                rejection.reason,
                            )
                    if rejection.feature == "ambiguous":
                        message = (
                            "Provider explicitly rejected one or more required "
                            f"request features (HTTP {status}) without identifying "
                            "which one."
                        )
                    else:
                        label = (
                            "JSON mode"
                            if rejection.feature == "json_mode"
                            else "tool calling"
                        )
                        message = (
                            f"Provider explicitly rejected required {label} "
                            f"(HTTP {status})."
                        )
                    replacement = _annotate_provider_error(
                        ProviderFeatureUnavailable(
                            message,
                            feature=rejection.feature,
                            confirmed_unsupported=rejection.confirmed_unsupported,
                            reason=rejection.reason,
                        ),
                        original,
                        self._redact,
                    )
                    _record(self.provider, self.model, purpose, success=False, latency_seconds=time.monotonic() - started, estimated_input_tokens=count.tokens, input_token_limit=self.max_input_tokens, input_token_count_method=count.method, input_token_count_reason=count_reason, request_config=request_config, compatibility=compatibility, http_status=status, error=error_details)
                    raise _translate_error(original, replacement, error_translator) from None
                if retryable and attempt < self.max_retries:
                    retry_after = _retry_after_seconds(original)
                    if retry_after is not None and retry_after > self.max_retry_after_seconds:
                        replacement = _annotate_provider_error(
                            ProviderUnavailable(
                                "Provider Retry-After exceeds configured maximum."
                            ),
                            original,
                            self._redact,
                        )
                        _record(self.provider, self.model, purpose, success=False, latency_seconds=time.monotonic() - started, estimated_input_tokens=count.tokens, input_token_limit=self.max_input_tokens, input_token_count_method=count.method, input_token_count_reason=count_reason, request_config=request_config, compatibility=compatibility, http_status=status, error=error_details)
                        raise _translate_error(original, replacement, error_translator) from None
                    delay = retry_after if retry_after is not None else min(60.0, 1.0 * (2 ** attempt)) + self._random() * 0.5
                    self._sleep(delay)
                    continue
                if retryable:
                    replacement: Exception = ProviderUnavailable(
                        "Provider rate limit or server error persisted after retry limit."
                    )
                elif status == 400:
                    replacement = ProviderInvalidRequest(
                        "Provider rejected the request as invalid (HTTP 400). "
                        "The provider response did not establish an unsupported "
                        "feature; inspect request_config and error details."
                    )
                else:
                    replacement = RuntimeError(
                        _redact_text(str(original), self._api_key)
                    )
                replacement = _annotate_provider_error(
                    replacement,
                    original,
                    self._redact,
                )
                _record(self.provider, self.model, purpose, success=False, latency_seconds=time.monotonic() - started, estimated_input_tokens=count.tokens, input_token_limit=self.max_input_tokens, input_token_count_method=count.method, input_token_count_reason=count_reason, request_config=request_config, compatibility=compatibility, http_status=status, error=error_details)
                raise _translate_error(original, replacement, error_translator) from None
            self._observe_success(kwargs, response)
            _record(self.provider, self.model, purpose, response, success=True, latency_seconds=time.monotonic() - started, estimated_input_tokens=count.tokens, input_token_limit=self.max_input_tokens, input_token_count_method=count.method, input_token_count_reason=count_reason, request_config=request_config, compatibility=compatibility)
            return response
        raise AssertionError("unreachable")
    def explore(
        self, system_instruction: str, prompt: str, tools: list[Callable[..., Any]]
    ) -> tuple[Any, Any, int]:
        """Explore with a bounded number of tool rounds.

        The last round keeps the tool definitions, because the history contains
        tool messages, but disables tool choice and asks for a final answer. It
        is the only round whose result can be returned without a follow-up
        request, so tool calls requested there are never executed. If that
        round still has no usable text, one answer-only request runs without
        tool definitions before the exploration fails with the reason.
        """
        functions = {tool.__name__: tool for tool in tools}
        tool_specs = [_qwen_tool_schema(tool) for tool in tools]
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}, {"role": "user", "content": prompt}]
        rounds_used = 0
        for round_number in range(1, self.exploration_rounds + 1):
            final_round = round_number == self.exploration_rounds
            if final_round:
                messages.append({"role": "user", "content": _FINAL_ROUND_INSTRUCTION})
            request: dict[str, Any] = {"messages": messages, "tools": tool_specs}
            if final_round:
                request["tool_choice"] = "none"
            response = self._call("exploration", **request)
            rounds_used += 1
            try:
                message = response.choices[0].message
            except (AttributeError, IndexError, TypeError) as error:
                raise MalformedProviderResponse("Model returned no chat message.") from error
            if final_round:
                content, failure = _usable_final_text(message)
                if content is None:
                    return self._retry_final_answer(
                        messages, rounds_used, failure
                    )
                # Tool calls requested here are never executed, so keeping
                # them would send an assistant tool_calls message without the
                # matching tool replies. Return only the answer text; provider
                # extras such as refusal or annotations are dropped too.
                messages.append({"role": "assistant", "content": content})
                return messages, response, rounds_used
            if not message.tool_calls:
                content, _ = _usable_final_text(message)
                if content is not None:
                    messages.append(message.model_dump(exclude_none=True))
                    return messages, response, rounds_used
                # An empty turn with no tool call is not a usable final answer,
                # so keep the forced final round available instead of ending
                # exploration early.
                messages.append({"role": "user", "content": _NO_PROGRESS_INSTRUCTION})
                continue
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                try:
                    result = functions[call.function.name](**json.loads(call.function.arguments or "{}"))
                    content = _tool_result_text(result)
                except Exception as error:
                    content = json.dumps({"error": str(error)})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        raise AssertionError("exploration rounds must include a final round")

    def _retry_final_answer(
        self, messages: list[dict[str, Any]], rounds_used: int, failure: str
    ) -> tuple[Any, Any, int]:
        """Ask once more for text with no tools after an unusable final round."""
        response = self._call(
            "exploration",
            messages=[
                *messages,
                {"role": "user", "content": _ANSWER_ONLY_RETRY_INSTRUCTION},
            ],
        )
        rounds_used += 1
        try:
            message = response.choices[0].message
        except (AttributeError, IndexError, TypeError) as error:
            raise MalformedProviderResponse(
                "Exploration budget reached after "
                f"{self.exploration_rounds} rounds: the forced final round "
                f"{failure}; the answer-only retry returned no chat message."
            ) from error
        content, retry_failure = _usable_final_text(message)
        if content is not None:
            messages.append({"role": "assistant", "content": content})
            return messages, response, rounds_used
        raise MalformedProviderResponse(
            "Exploration budget reached after "
            f"{self.exploration_rounds} rounds: the forced final round "
            f"{failure}; the answer-only retry {retry_failure}."
        )
    def structured(self, system_instruction: str, contents: Any, schema: type[BaseModel], purpose: str) -> Any:
        messages = list(contents) if isinstance(contents, list) else [{"role": "user", "content": str(contents)}]
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": system_instruction})
        if self.capabilities.json_mode is False:
            return self._text_json_fallback(
                messages,
                schema,
                purpose,
                decision="skip_known_unsupported",
                reason=(
                    "JSON mode was explicitly rejected by an earlier request; "
                    "the rejected configuration was not sent again."
                ),
                original_call_number=None,
                original_error=None,
                confirmed_unsupported=True,
            )
        if purpose in _SCHEMA_IN_PROMPT_PURPOSES and is_deepseek_v41_flash(self.model):
            return self._text_json_fallback(
                messages,
                schema,
                purpose,
                decision="schema_in_prompt",
                reason=(
                    "This model's prompt template presents JSON mode as a "
                    "literal schema, which the model can echo back; the real "
                    "schema was sent in the prompt instead."
                ),
                original_call_number=None,
                original_error=None,
                confirmed_unsupported=False,
            )
        try:
            return self._call(
                purpose,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except ProviderFeatureUnavailable as error:
            if error.feature != "json_mode":
                raise
            original_call_number = _last_call_number()
            _annotate_call(
                original_call_number,
                compatibility={
                    "feature": "json_mode",
                    "decision": "fallback",
                    "reason": error.reason,
                    "fallback": _TEXT_JSON_FALLBACK,
                    "confirmed_unsupported": error.confirmed_unsupported,
                },
            )
            return self._text_json_fallback(
                messages,
                schema,
                purpose,
                decision="fallback",
                reason=error.reason,
                original_call_number=original_call_number,
                original_error=error,
                confirmed_unsupported=error.confirmed_unsupported,
            )

    def _text_json_fallback(
        self,
        messages: list[dict[str, Any]],
        schema: type[BaseModel],
        purpose: str,
        *,
        decision: str,
        reason: str,
        original_call_number: int | None,
        original_error: Exception | None,
        confirmed_unsupported: bool,
    ) -> Any:
        """Ask for JSON as plain text and validate the returned text locally."""
        compatibility: dict[str, Any] = {
            "feature": "json_mode",
            "decision": decision,
            "reason": reason,
            "fallback": _TEXT_JSON_FALLBACK,
            "confirmed_unsupported": confirmed_unsupported,
        }
        if original_call_number is not None:
            compatibility["original_call_number"] = original_call_number
        else:
            evidence = self.capabilities.evidence.get("json_mode")
            if evidence:
                compatibility["capability_evidence"] = evidence
        fallback_messages = [
            *(
                dict(message) if isinstance(message, Mapping) else message
                for message in messages
            ),
            {"role": "user", "content": _json_fallback_instruction(schema)},
        ]
        try:
            response = self._call(
                purpose,
                messages=fallback_messages,
                compatibility=compatibility,
            )
        except Exception as fallback_error:
            if isinstance(fallback_error, ContextTooLarge):
                raise
            if decision == "schema_in_prompt":
                # Nothing was rejected before this request, so its own error
                # is the whole story.
                raise
            fallback_call_number = _last_call_number()
            _annotate_call(
                fallback_call_number,
                compatibility={"fallback_result": "failed"},
            )
            _annotate_call(
                original_call_number,
                compatibility={
                    "fallback_result": "failed",
                    "fallback_call_number": fallback_call_number,
                },
            )
            raise self._compatibility_error(
                original_error, fallback_error
            ) from None
        fallback_call_number = _last_call_number()
        validation = _validation_details(response, schema, self._redact)
        _annotate_call(
            fallback_call_number,
            compatibility={"fallback_result": "succeeded"},
            validation=validation,
        )
        _annotate_call(
            original_call_number,
            compatibility={
                "fallback_result": "succeeded",
                "fallback_call_number": fallback_call_number,
            },
        )
        return response

    def _compatibility_error(
        self, original_error: Exception | None, fallback_error: Exception
    ) -> ProviderCompatibilityError:
        """Describe both failures without exposing request or response secrets."""
        fallback_label = _error_label(fallback_error)
        fallback_message = _cap_text(
            self._redact(str(fallback_error).strip() or fallback_label), 500
        )
        if original_error is None:
            message = (
                "JSON mode is already known to be unsupported; the text-mode "
                "compatibility fallback also failed "
                f"({fallback_label}: {fallback_message})."
            )
        else:
            original_label = _error_label(original_error)
            message = (
                f"Provider explicitly rejected JSON mode ({original_label}); "
                "the text-mode compatibility fallback also failed "
                f"({fallback_label}: {fallback_message})."
            )
        error = ProviderCompatibilityError(
            message,
            feature="json_mode",
            original_error=original_error,
            fallback_error=fallback_error,
        )
        status = _response_status(fallback_error)
        if status is None and original_error is not None:
            status = _response_status(original_error)
        if status is not None:
            error.status_code = status
        body = getattr(fallback_error, "provider_body", None)
        if isinstance(body, str) and body:
            error.provider_body = body
        return error

    def _redact(self, text: str) -> str:
        """Remove the configured API key and common credentials from a message."""
        return _redact_text(text, self._api_key)

    def _preflight_error(
        self, original: Exception, fallback: Exception
    ) -> ProviderPreflightError:
        """Translate one failed preflight request into a cause-specific error."""
        status = _response_status(original)
        detail = self._redact(str(fallback).strip() or type(original).__name__)
        body = _response_body(original)
        if body:
            detail = f"{detail}; provider body: {_cap_text(self._redact(body), 500)}"
        attempts = self.max_retries + 1
        endpoint = self.base_url_host or "the provider"
        rejection = _feature_rejection(
            original, json_mode=False, tool_calling=True
        )
        if rejection is not None:
            if rejection.feature == "ambiguous":
                feature_detail = "one or more requested features"
            else:
                feature_detail = "tool calling"
            return ProviderToolCallError(
                f"{self.display_name} preflight failed: the provider rejected "
                f"{feature_detail} for model {self.model!r} ({detail})."
            )
        if status in (401, 403):
            return ProviderAuthError(
                f"{self.display_name} preflight failed: authentication rejected "
                f"(HTTP {status}) for model {self.model!r} at {endpoint}; "
                f"check {self.provider.upper()}_API_KEY ({detail}).",
                status_code=status,
            )
        if status is not None:
            if status == 429 or 500 <= status < 600:
                message = (
                    f"{self.display_name} preflight failed: HTTP {status} for "
                    f"model {self.model!r} at {endpoint} persisted after "
                    f"{attempts} attempt(s) ({detail})."
                )
            else:
                unsupported = (
                    ""
                    if status != 400
                    else " The provider response did not identify an unsupported "
                    "feature."
                )
                message = (
                    f"{self.display_name} preflight failed: HTTP {status} for "
                    f"model {self.model!r} at {endpoint}; check the model name, "
                    f"base URL, and account access.{unsupported} ({detail})."
                )
            return ProviderHTTPError(message, status_code=status)
        if _is_timeout_error(original):
            return ProviderTimeoutError(
                f"{self.display_name} preflight failed: the request timed out "
                f"after {attempts} attempt(s) for model {self.model!r} at "
                f"{endpoint}; check network access and the provider endpoint."
            )
        if _is_transport_error(original):
            return ProviderNetworkError(
                f"{self.display_name} preflight failed: could not reach "
                f"{endpoint} after {attempts} attempt(s) "
                f"({type(original).__name__}: "
                f"{self._redact(str(original))})."
            )
        return ProviderPreflightError(
            f"{self.display_name} preflight failed: {detail}"
        )

    def preflight(self) -> None:
        """Verify the provider can answer with a tool call before any entry.

        The request mirrors how the agent calls the model — one function tool
        and ``tool_choice="auto"`` — so the check fails for the same reasons
        real calls would: a bad key, base URL, model, endpoint, or missing tool
        support. Every failure raises a cause-specific error instead of being
        reported as an empty run.
        """
        response = self._call(
            "provider_preflight",
            messages=[
                {"role": "system", "content": "You are a connectivity check."},
                {"role": "user", "content": "Call the ping tool with no arguments."},
            ],
            tools=[_PREFLIGHT_TOOL],
            tool_choice="auto",
            error_translator=self._preflight_error,
        )
        try:
            message = response.choices[0].message
        except (AttributeError, IndexError, TypeError) as error:
            raise ProviderPreflightError(
                f"{self.display_name} preflight failed: the provider returned no "
                "chat message."
            ) from error
        calls = list(getattr(message, "tool_calls", None) or [])
        if not calls:
            content = getattr(message, "content", None)
            reply = self._redact(str(content).strip())[:80] if content else ""
            preview = f" (reply: {reply!r})" if reply else ""
            raise ProviderToolCallError(
                f"{self.display_name} preflight failed: the model replied with "
                f"text and no tool call{preview}; tool calling is required for "
                "repository exploration."
            )
        call = calls[0]
        name = getattr(getattr(call, "function", None), "name", None)
        if name != "ping":
            raise ProviderToolCallError(
                f"{self.display_name} preflight failed: the model called "
                f"{name!r} instead of the ping tool."
            )
        if not getattr(call, "id", None):
            raise ProviderToolCallError(
                f"{self.display_name} preflight failed: the ping tool call had "
                "no id, so tool results cannot be returned."
            )
        arguments = getattr(call.function, "arguments", None)
        try:
            decoded = json.loads(arguments or "{}")
        except (TypeError, ValueError) as error:
            raise ProviderToolCallError(
                f"{self.display_name} preflight failed: the ping tool call "
                f"arguments were not valid JSON ({arguments!r})."
            ) from error
        if not isinstance(decoded, dict):
            raise ProviderToolCallError(
                f"{self.display_name} preflight failed: the ping tool call "
                f"arguments must be a JSON object, got "
                f"{type(decoded).__name__} ({arguments!r})."
            )


class QwenProvider(OpenAICompatibleProvider):
    display_name = "Qwen"

    def __init__(self, model: str, api_key: str, base_url: str = QWEN_OPENROUTER_BASE_URL, **kwargs: Any) -> None:
        super().__init__("qwen", model, api_key, base_url, **kwargs)


class TokenHarborProvider(OpenAICompatibleProvider):
    display_name = "Token Harbor"

    def __init__(self, model: str, api_key: str, base_url: str = TOKENHARBOR_BASE_URL, **kwargs: Any) -> None:
        super().__init__("tokenharbor", model, api_key, base_url, **kwargs)


def _record(provider: str, model: str, purpose: str, response: Any = None, *, success: bool, latency_seconds: float, estimated_input_tokens: int | None = None, input_token_limit: int | None = None, input_token_count_method: str | None = None, input_token_count_reason: str | None = None, request_config: dict[str, Any] | None = None, http_status: int | None = None, error: dict[str, Any] | None = None, compatibility: dict[str, Any] | None = None) -> None:
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record(provider, model, purpose, response, success=success, latency_seconds=latency_seconds, estimated_input_tokens=estimated_input_tokens, input_token_limit=input_token_limit, input_token_count_method=input_token_count_method, input_token_count_reason=input_token_count_reason, request_config=request_config, http_status=http_status, error=error, compatibility=compatibility)


def coerce_provider(client: Any) -> LLMProvider:
    """Adapt the old Gemini SDK client or return an already-configured provider."""
    if isinstance(client, LLMProvider):
        return client
    return GeminiProvider(client)


def provider_from_environment(**overrides: Any) -> LLMProvider:
    settings = LLMSettings.from_environment(**overrides)
    if settings.provider == "gemini":
        from google import genai
        return GeminiProvider(genai.Client(), settings.model)
    if settings.provider == "tokenharbor":
        api_key = os.getenv("TOKENHARBOR_API_KEY")
        if not api_key:
            raise ValueError("TOKENHARBOR_API_KEY must be set when LLM_PROVIDER=tokenharbor.")
        return TokenHarborProvider(settings.model, api_key, settings.base_url or TOKENHARBOR_BASE_URL, max_input_tokens=settings.max_input_tokens, max_retries=settings.max_retries, max_retry_after_seconds=settings.max_retry_after_seconds)
    api_key = os.getenv("QWEN_API_KEY")
    if not api_key:
        raise ValueError("QWEN_API_KEY must be set when LLM_PROVIDER=qwen.")
    return QwenProvider(settings.model, api_key, settings.base_url or QWEN_OPENROUTER_BASE_URL, max_input_tokens=settings.max_input_tokens, max_retries=settings.max_retries, max_retry_after_seconds=settings.max_retry_after_seconds)
