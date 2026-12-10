"""Native OpenAI-compatible chat and tool message normalization from Lebench."""

import json
from uuid import uuid4

from shared.evaluation.api import completion_message, response_usage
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
                 max_retries=3, backoff=2, reasoning_field="omit", redaction_keys=(), context_window=None):
        if extra_body is None:
            extra_body = {}
        if not isinstance(extra_body, dict):
            raise ValueError("Chat extra body must be a JSON object")
        if conflicts := REQUEST_FIELDS.intersection(extra_body):
            raise ValueError("Chat extra body cannot override: " + ", ".join(sorted(conflicts)))
        if reasoning_field not in {"omit", "reasoning_content", "reasoning"}:
            raise ValueError("Invalid assistant reasoning replay field")
        self.url = api_base_url(base_url, "GENERATOR_BASE_URL") + "/chat/completions"
        self.model, self.api_key = model, api_key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.context_window = context_window
        self.extra_body = dict(extra_body)
        self.max_retries, self.backoff = max_retries, backoff
        self.reasoning_field = reasoning_field
        self.redaction_keys = (*redaction_keys, api_key)

    def wire_messages(self, messages):
        wire_messages = []
        for message in messages:
            wire = {key: value for key, value in message.items() if key != "reasoning_content"}
            if message["role"] == "assistant" and self.reasoning_field != "omit":
                wire[self.reasoning_field] = message.get("reasoning_content", "")
            wire_messages.append(wire)
        return wire_messages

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
            assistant = assistant_message(message)
            call.update(finish_reason=finish, usage=response_usage(envelope))
            if (finish not in {None, "stop", "length", "max_tokens", "max_output_tokens",
                               "content_filter", "tool_calls", "function_call"}
                    or finish == "tool_calls" and not assistant.get("tool_calls")):
                raise ValueError("Invalid Chat Completions finish_reason or missing native tool calls")
            return assistant

        return post_json(self.url, payload, api_key=self.api_key, timeout=self.timeout, max_retries=self.max_retries,
                         backoff=self.backoff, validate=validate, keys=self.redaction_keys,
                         context_window=self.context_window, on_request=on_request)
