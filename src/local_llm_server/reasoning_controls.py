"""Registry-owned, opt-in request controls; never silently drop unsupported controls."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from .core.contracts import ErrorCode, GenerationOptions, InferenceError

_EFFORT_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}
_TEMPLATE_KEYS = {"reasoning_effort", "reasoning_strength"}


def validate_reasoning_controls(raw: Any, *, backend: str, thinking_mode: str) -> dict[str, Any]:
    if raw is None or raw == {}:
        return {}
    if not isinstance(raw, dict) or set(raw) - {"effort_levels", "effort_template_key", "budget_supported", "system_strength_values"}:
        raise ValueError("reasoning_controls must contain only effort_levels, effort_template_key, budget_supported, system_strength_values")
    if backend != "llama_server" or thinking_mode not in {"always", "switchable"}:
        raise ValueError("reasoning_controls requires a thinking-capable llama_server")
    levels = raw.get("effort_levels", [])
    key = raw.get("effort_template_key")
    if not isinstance(levels, list) or any(not isinstance(x, str) or x not in _EFFORT_LEVELS for x in levels):
        raise ValueError("invalid reasoning_controls.effort_levels")
    if len(set(levels)) != len(levels) or (bool(levels) != (key is not None)) or (key is not None and key not in _TEMPLATE_KEYS):
        raise ValueError("reasoning effort requires unique levels and a supported template key")
    budget = raw.get("budget_supported", False)
    if type(budget) is not bool:
        raise ValueError("reasoning_controls.budget_supported must be boolean")
    strengths = raw.get("system_strength_values", [])
    if not isinstance(strengths, list) or any(type(n) is not int or n <= 0 for n in strengths) or len(set(strengths)) != len(strengths):
        raise ValueError("reasoning_controls.system_strength_values must be unique positive integers")
    result = {"effort_levels": list(levels), "effort_template_key": key, "budget_supported": budget}
    if strengths:
        result["system_strength_values"] = list(strengths)
    return result


def reasoning_backend_kwargs(
    generation: GenerationOptions, config: Mapping[str, Any],
    *, messages: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    effort, budget, strength = generation.reasoning_effort, generation.reasoning_budget, generation.reasoning_strength
    if effort is None and budget is None and strength is None:
        return {}
    controls = config.get("reasoning_controls") or {}
    if (config.get("backend") != "llama_server" or config.get("thinking_mode") not in {"always", "switchable"}
            or generation.enable_thinking is False
            or (config.get("thinking_mode") == "switchable" and generation.enable_thinking is not True
                and not config.get("enable_thinking"))):
        raise InferenceError(ErrorCode.INVALID_REQUEST, "Reasoning controls require an enabled, supported thinking runtime.")
    result: dict[str, Any] = {}
    if effort is not None:
        key = controls.get("effort_template_key")
        if effort not in controls.get("effort_levels", []) or key not in _TEMPLATE_KEYS:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Requested reasoning effort is not supported by this model.")
        result["chat_template_kwargs"] = {key: effort}
    if strength is not None:
        if effort is not None:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Choose reasoning_effort or reasoning_strength, not both.")
        if type(strength) is not int or strength not in controls.get("system_strength_values", []):
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Requested numeric reasoning strength is not supported by this model.")
        # Explicit registry opt-in only: verified templates suppress their default
        # strength when this instruction is present in the first system message.
        # Preserve task instructions and reject ambiguous pre-existing controls.
        copied = [dict(message) for message in messages]
        directive = f"Reasoning strength: {strength}."
        for message in copied:
            if message.get("role") in {"system", "developer"}:
                content = message.get("content")
                if not isinstance(content, str) or re.search(r"reasoning\s+(strength|effort)\s*:", content, re.I):
                    raise InferenceError(ErrorCode.INVALID_REQUEST, "Numeric reasoning strength requires unambiguous text system instructions.")
        if copied and copied[0].get("role") in {"system", "developer"}:
            prior = copied[0]["content"]
            copied[0]["content"] = prior + "\n\n" + directive if prior else directive
        else:
            copied.insert(0, {"role": "system", "content": directive})
        result["messages"] = copied
    if budget is not None:
        if type(budget) is not int or budget < 0 or controls.get("budget_supported") is not True:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Reasoning token budget is not supported by this model/parser.")
        if generation.max_tokens is not None and budget >= generation.max_tokens:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Reasoning budget must leave room for the final answer.")
        result["reasoning_budget_tokens"] = budget
        # Injected by llama-server only when the budget is exhausted, right before
        # the end-of-thinking tag, so a cut-off model is told to answer now.
        if generation.reasoning_budget_message is not None:
            result["reasoning_budget_message"] = generation.reasoning_budget_message
    elif generation.reasoning_budget_message is not None:
        raise InferenceError(ErrorCode.INVALID_REQUEST, "reasoning_budget_message requires reasoning_budget.")
    return result
