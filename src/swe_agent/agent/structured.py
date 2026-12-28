"""Parse structured provider responses into Pydantic models."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError


ModelT = TypeVar("ModelT", bound=BaseModel)
_MAX_OBJECT_STARTS = 2_000


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Return the complete, outermost JSON objects found anywhere in a reply."""
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    start = text.find("{")
    for _ in range(_MAX_OBJECT_STARTS):
        if start == -1:
            break
        try:
            value, end = decoder.raw_decode(text, start)
            # Half of a surrogate pair decodes but can never be saved.
            json.dumps(value, ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError):
            end = start + 1
        else:
            objects.append(value)
        start = text.find("{", end)
    return objects


def reply_json(text: str) -> Any | None:
    """Return a reply's JSON value, looking inside fences or prose if needed."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        value = None
    if isinstance(value, dict):
        return value
    objects = _json_objects(text)
    return objects[-1] if objects else value


def _validate_text(text: str, model: type[ModelT]) -> ModelT:
    """Validate reply text, tolerating Markdown fences or prose around the JSON.

    Text mode cannot force a bare JSON object. When the whole reply is not
    valid, the last complete object that fits the schema is used, because a
    model that shows a draft puts its final answer after it.
    """
    try:
        return model.model_validate_json(text)
    except ValidationError:
        first = text.find("{")
        if first == -1:
            raise
    objects = _json_objects(text)
    for value in reversed(objects):
        try:
            return model.model_validate(value)
        except ValidationError:
            continue
    # Describe the JSON itself, not the fences or prose around it: which fields
    # are missing, or that the object stopped halfway.
    if text.lstrip().startswith("{") or not objects:
        return model.model_validate_json(
            text[first:].rstrip().removesuffix("```").rstrip()
        )
    return model.model_validate(objects[-1])


def parse_structured_response(response: Any, model: type[ModelT]) -> ModelT:
    """Return a Pydantic model from the provider's parsed or JSON response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, model):
        return parsed
    if isinstance(parsed, dict):
        return model.model_validate(parsed)
    if isinstance(parsed, str):
        return _validate_text(parsed, model)

    response_text = getattr(response, "text", None)
    if not response_text:
        choices = getattr(response, "choices", None)
        if isinstance(choices, (list, tuple)) and choices:
            response_text = getattr(getattr(choices[0], "message", None), "content", None)
    if isinstance(response_text, str) and response_text:
        return _validate_text(response_text, model)

    raise ValueError("The provider did not produce a parseable structured response.")
