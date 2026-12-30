"""Native OpenAI-compatible chat and tool message normalization from Lebench."""

import json
from contextlib import nullcontext
from uuid import uuid4

from shared.evaluation.api import RequestFailure, TRUNCATED_FINISH_REASONS, completion_message, response_usage
from shared.evaluation.config import REQUEST_FIELDS, api_base_url
from shared.evaluation.context import output_token_budget

from .harness import CONCLUSION_TOOL_NAMES, TOOL_SPECS
from .network import post_json


def _tool(name, description, properties, required):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties, 'required': required}}}


ARGUMENT_SCHEMAS = {
    'string': {'type': 'string'},
    'relative path': {'type': 'string'},
    'YYYY-MM-DD': {'type': 'string'},
    'integer 1..20': {'type': 'integer', 'minimum': 1, 'maximum': 20},
    'array of strings': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 100},
    'number or decimal string': {'anyOf': [{'type': 'number'}, {'type': 'string'}]},
}


def _native_tool(spec):
    properties = {name: ARGUMENT_SCHEMAS[kind]
                  for name, kind in spec['arguments'].items()}
    required = [name for name in properties
                if not (spec['name'] == 'search_legal_rules' and name == 'top_k')]
    return _tool(spec['name'], spec['description'], properties, required)


TOOLS = [_native_tool(spec) for spec in TOOL_SPECS]
CONCLUSION_TOOLS = [tool for tool in TOOLS if tool['function']['name'] in CONCLUSION_TOOL_NAMES]

_TOKENIZE_FIELDS = (
    "chat_template_kwargs", "chat_template", "mm_processor_kwargs", "add_generation_prompt",
    "continue_final_message", "add_special_tokens",
)


class TokenCountError(RuntimeError):
    def __init__(self, message: str, *, overflow: bool = False):
        super().__init__(message)
        self.overflow = overflow


def tokenizer_url(base_url: str, override: str = "") -> str:
    base = api_base_url(base_url, "GENERATOR_BASE_URL")
    return api_base_url(override, "TOKEN_COUNT_URL") if override else base.removesuffix("/v1") + "/tokenize"


def context_rejection(exc: RequestFailure) -> bool:
    detail = str(exc).casefold()
    return (exc.kind == "context_overflow" or exc.calls[-1].get("status_code") == 413
            or "request entity too large" in detail or "payload too large" in detail)


def assistant_message(raw):
    content = raw.get("content")
    if isinstance(content, list):
        parts = [item.get("text") for item in content if isinstance(item, dict) and item.get("type") == "text"]
        if any(not isinstance(part, str) for part in parts):
            raise ValueError("Assistant text parts must contain text")
        content = "".join(parts)
    if content is not None and not isinstance(content, str):
        raise ValueError("Assistant content must be text or null")
    if content is not None:
        content.encode("utf-8")
    reasoning = raw.get("reasoning_content") or raw.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    reasoning.encode("utf-8")
    calls = raw.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise ValueError("Assistant tool_calls must be a list")
    normalized, ids = [], set()
    for call in calls:
        if (not isinstance(call, dict) or call.get("type", "function") != "function"
                or not isinstance(call.get("function"), dict)):
            raise ValueError("Assistant tool call must contain a function object")
        function = call["function"]
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        if not isinstance(arguments, str):
            raise ValueError("Assistant tool arguments must be JSON text")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Assistant tool requires a function name")
        identifier = call.get("id") or f"call_{uuid4().hex}"
        if not isinstance(identifier, str) or identifier in ids:
            raise ValueError("Assistant tool_call id is invalid or duplicated")
        for field in (identifier, name, arguments):
            field.encode("utf-8")
        ids.add(identifier)
        normalized.append({"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}})
    message = {"role": "assistant", "content": content or "", "reasoning_content": reasoning}
    if normalized:
        message["tool_calls"] = normalized
    return message


class ChatClient:
    def __init__(self, base_url, model, api_key="EMPTY", timeout=600, max_tokens=4096, extra_body=None,
                 max_retries=3, backoff=2, reasoning_field="omit", redaction_keys=(), context_window=None,
                 token_count_url="", token_count_key=None, wait_for_request=None, token_count_mode="tokenizer",
                 request_slot=None):
        if extra_body is None:
            extra_body = {}
        if not isinstance(extra_body, dict):
            raise ValueError("Chat extra body must be a JSON object")
        if conflicts := REQUEST_FIELDS.intersection(extra_body):
            raise ValueError("Chat extra body cannot override: " + ", ".join(sorted(conflicts)))
        if reasoning_field not in {"omit", "reasoning_content", "reasoning"}:
            raise ValueError("Invalid assistant reasoning replay field")
        self.url = api_base_url(base_url, "GENERATOR_BASE_URL") + "/chat/completions"
        self.token_count_url = tokenizer_url(base_url, token_count_url)
        self.model, self.api_key = model, api_key
        self.token_count_key = api_key if token_count_key is None else token_count_key
        self.token_count_source = "estimated_utf8" if token_count_mode == "estimate" else "vllm_tokenize"
        self.wait_for_request = wait_for_request
        self.request_slot = request_slot
        self.timeout, self.max_tokens = timeout, max_tokens
        self.context_window = context_window
        self.extra_body = dict(extra_body)
        self.max_retries, self.backoff = max_retries, backoff
        self.reasoning_field = reasoning_field
        self.redaction_keys = (*redaction_keys, api_key, self.token_count_key)

    def wire_messages(self, messages):
        wire_messages = []
        for message in messages:
            wire = {key: value for key, value in message.items() if key != "reasoning_content"}
            if message["role"] == "assistant" and self.reasoning_field != "omit":
                wire[self.reasoning_field] = message.get("reasoning_content", "")
            wire_messages.append(wire)
        return wire_messages

    def count_tokens(self, messages, *, tools=()) -> tuple[int, int | None]:
        payload = {"model": self.model, "messages": self.wire_messages(messages), "add_generation_prompt": True}
        if tools:
            payload["tools"] = tools
        payload.update({key: self.extra_body[key] for key in _TOKENIZE_FIELDS if key in self.extra_body})
        if payload.get("continue_final_message") and "add_generation_prompt" not in self.extra_body:
            payload["add_generation_prompt"] = False
        if self.token_count_source == "estimated_utf8":
            wire = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            # Count UTF-8 bytes and leave room for provider-specific prompt formatting.
            return len(wire) + 256, None

        def validate(envelope, _call):
            count = envelope.get("count") if isinstance(envelope, dict) else None
            if type(count) is not int or count < 0:
                raise ValueError("Tokenizer response must include a nonnegative integer count")
            maximum = envelope.get("max_model_len")
            return count, maximum if type(maximum) is int and maximum > 0 else None

        try:
            result, _ = post_json(
                self.token_count_url, payload, api_key=self.token_count_key, timeout=self.timeout, max_retries=self.max_retries,
                backoff=self.backoff, validate=validate, keys=self.redaction_keys,
            )
        except RequestFailure as exc:
            raise TokenCountError(f"Tokenizer at {self.token_count_url}: {exc}", overflow=context_rejection(exc)) from exc
        return result

    def complete(self, messages, *, tools=TOOLS, max_tokens=None, on_request=None):
        budget = self.max_tokens if max_tokens is None else max_tokens
        payload = {"model": self.model, "messages": self.wire_messages(messages),
                   "max_tokens": output_token_budget(budget, self.context_window),
                   "stream": False, **self.extra_body}
        if tools:
            payload.update(tools=tools, tool_choice="auto")

        def validate(envelope, call):
            message, finish = completion_message(envelope)
            if (not {"content", "reasoning", "reasoning_content", "tool_calls", "refusal"}.intersection(message)
                    and finish in {None, "stop"}):
                raise ValueError("Chat response is missing assistant content")
            # A provider may stop mid-tool-call. Retain the finish reason and any text for repair.
            if finish in TRUNCATED_FINISH_REASONS:
                message = {key: value for key, value in message.items() if key != "tool_calls"}
            assistant = assistant_message(message)
            call.update(finish_reason=finish, usage=response_usage(envelope))
            if (finish not in {None, "stop", "length", "max_tokens", "max_output_tokens",
                               "content_filter", "tool_calls", "function_call"}
                    or finish == "tool_calls" and not assistant.get("tool_calls")):
                raise ValueError("Invalid Chat Completions finish_reason or missing native tool calls")
            return assistant

        with self.request_slot if self.request_slot is not None else nullcontext():
            return post_json(self.url, payload, api_key=self.api_key, timeout=self.timeout, max_retries=self.max_retries,
                             backoff=self.backoff, validate=validate, keys=self.redaction_keys,
                             context_window=self.context_window, on_request=on_request,
                             before_request=self.wait_for_request)
