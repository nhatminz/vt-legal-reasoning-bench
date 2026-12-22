"""Direct HTTP calls for the Lebench chat and embedding endpoints."""

import http.client
import json
import time
import urllib.error
import urllib.request
from uuid import uuid4

from shared.evaluation.api import RequestFailure, http_failure, redact, retry_delay, server_error_details
from shared.evaluation.context import retry_output_budget
from shared.evaluation.storage import strict_json


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def urlopen_direct(request, timeout):
    """Use the explicitly configured endpoint without an ambient proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    return opener.open(request, timeout=timeout)


def post_json(url, payload, *, api_key, timeout, max_retries, backoff, validate, keys=(), context_window=None,
              on_request=None, before_request=None):
    keys = (*keys, api_key)
    calls = []
    transient_retries = 0
    adjusted = False
    while True:
        request_id = uuid4().hex
        headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                                         headers=headers)
        call = {"request_id": request_id, "attempt": len(calls) + 1}
        if "max_tokens" in payload:
            call["max_tokens"] = payload["max_tokens"]
        calls.append(call)
        if before_request is not None:
            before_request()
        if on_request is not None:
            on_request(payload, call)
        started = time.monotonic()
        retry_after = None
        text = None
        try:
            with urlopen_direct(request, timeout=timeout) as response:
                if hasattr(response, "status"):
                    call["status_code"] = response.status
                if hasattr(response, "headers") and response.headers.get("x-request-id"):
                    call["server_request_id"] = redact(response.headers["x-request-id"], keys)
                raw = response.read()
                text = raw.decode("utf-8", errors="replace")
                return validate(strict_json(raw.decode("utf-8")), call), calls
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    detail = exc.read(64 * 1024).decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    detail = ""
            call["status_code"] = exc.code
            call["server_error"] = server_error_details(detail, keys)
            kind, message, retryable = http_failure(exc.code, call["server_error"])
            retry_after = exc.headers.get("retry-after") if exc.headers else None
        except (OSError, http.client.HTTPException) as exc:
            underlying = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            kind = "timeout" if isinstance(underlying, TimeoutError) else "transport_error"
            message, retryable = type(underlying).__name__, True
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            kind, message, retryable = "malformed_envelope", str(exc), True
            if text is not None:
                call["raw_response"] = redact(text, keys)
        finally:
            call["latency_seconds"] = time.monotonic() - started

        message = redact(message, keys)
        call.update(error_type=kind, error=message)
        if (not adjusted and kind == "context_overflow" and "max_tokens" in payload
                and call.get("status_code") in {400, 413, 422}):
            budget = retry_output_budget(message, payload["max_tokens"], context_window)
            if budget is not None:
                call["retry_max_tokens"] = budget
                payload = {**payload, "max_tokens": budget}
                adjusted = True
                continue
        if not retryable or transient_retries == max_retries:
            raise RequestFailure(kind, message, calls)
        delay = retry_delay(backoff, transient_retries, retry_after)
        call["retry_delay_seconds"] = delay
        transient_retries += 1
        time.sleep(delay)
