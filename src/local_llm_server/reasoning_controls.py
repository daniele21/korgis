"""Registry-owned, opt-in request controls; never silently drop unsupported controls."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .core.contracts import ErrorCode, GenerationOptions, InferenceError

_EFFORT_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}
_TEMPLATE_KEYS = {"reasoning_effort", "reasoning_strength"}


def validate_reasoning_controls(raw: Any, *, backend: str, thinking_mode: str) -> dict[str, Any]:
    if raw is None or raw == {}:
        return {}
    if not isinstance(raw, dict) or set(raw) - {"effort_levels", "effort_template_key", "budget_supported"}:
        raise ValueError("reasoning_controls must contain only effort_levels, effort_template_key, budget_supported")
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
    return {"effort_levels": list(levels), "effort_template_key": key, "budget_supported": budget}


def reasoning_backend_kwargs(generation: GenerationOptions, config: Mapping[str, Any]) -> dict[str, Any]:
    effort, budget = generation.reasoning_effort, generation.reasoning_budget
    if effort is None and budget is None:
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
    if budget is not None:
        if type(budget) is not int or budget < 0 or controls.get("budget_supported") is not True:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Reasoning token budget is not supported by this model/parser.")
        if generation.max_tokens is not None and budget >= generation.max_tokens:
            raise InferenceError(ErrorCode.INVALID_REQUEST, "Reasoning budget must leave room for the final answer.")
        result["reasoning_budget_tokens"] = budget
    return result
