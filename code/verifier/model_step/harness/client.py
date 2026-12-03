"""A thread-safe chat client with a disk cache, a cost ledger and a hard budget cap.

    client = LLM(budget_usd=0.25, ledger_path=".../ledger.jsonl", cache_dir=".../cache")
    out = client.chat(messages, purpose="effect", max_tokens=2000, tools=None, variant=0)
    out["content"], out["tool_calls"], out["usage"], out["cost_usd"], out["from_cache"]
    client.spent()   # the cost of every live call in the ledger (all processes that share it)

The request body: temperature 0, thinking switched off (reasoning_effort "none" and
reasoning.enabled false), max_tokens, optional JSON mode and optional OpenAI-style tools. An endpoint that refuses a
field (HTTP 400/422) is asked again without the JSON mode, then without the two thinking fields.

Cache: one file per (sha256 of endpoint + request body, variant). A hit costs nothing and writes no ledger row; the
variant is part of the key only, never of the request, so repeated calls can be kept apart while reruns are free.

Ledger: one JSONL row per live call (UTC time, purpose, model, request sha, variant, token counts, cost, latency,
attempts, finish reason; never any text). The budget check happens BEFORE each HTTP attempt: the worst case of the
attempt (every prompt token uncached, max_tokens of output) is reserved under a thread lock and a file lock, so
threads and processes sharing a ledger never pass the cap together. A call that timed out after the request was sent
is booked at its worst case (the server may have billed it).
"""

import contextlib
import hashlib
import json
import os
import random
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

from . import config

try:
    import fcntl
except ImportError:  # Windows: the budget is still enforced across threads, not across processes
    fcntl = None

RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529)
BYTES_PER_TOKEN_WORST = 2.0  # prompt-size estimate for the reservation; real ratio is about 3.5-4 for English and JSON


class BudgetExceeded(RuntimeError):
    """The next call could pass the budget cap; nothing was sent."""


class LLMError(RuntimeError):
    """The endpoint failed permanently or after all retries."""


class TransientError(Exception):
    """A failure worth retrying (raised by transports)."""

    def __init__(self, message, status=None, retry_after=None, sent=False):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.sent = sent  # True when the request may have reached the model (a read timeout): billed unknown


class PermanentError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def cost_of(usage, price=None):
    """Token counts and cost of one response's usage block, at the prices of config.PRICE (per million tokens)."""
    price = price or config.PRICE
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0)
    usd = ((prompt - cached) * price["input"] + cached * price["cached"] + output * price["output"]) / 1e6
    return {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": output, "cost_usd": usd}


def worst_case_usd(body, price=None):
    price = price or config.PRICE
    size = len(canonical({k: body.get(k) for k in ("messages", "tools")}).encode("utf-8"))
    prompt = size / BYTES_PER_TOKEN_WORST + 64
    return (prompt * price["input"] + int(body.get("max_tokens") or 4096) * price["output"]) / 1e6


# --- transports


class HttpTransport:
    """POST to an OpenAI-compatible endpoint (config.ENDPOINT), verifying TLS for https."""

    def __init__(self, endpoint=None, key=None, timeout_s=300):
        self.endpoint = endpoint or config.ENDPOINT
        self.key = key or config.API_KEY
        self.timeout_s = timeout_s
        cafile = os.environ.get("SSL_CERT_FILE") or (config.CA_BUNDLE if os.path.exists(config.CA_BUNDLE) else None)
        self.context = ssl.create_default_context(cafile=cafile) if self.endpoint.startswith("https") else None

    def __call__(self, body):
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s, context=self.context) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace") if exc.fp else ""
            if exc.code in RETRY_STATUS:
                raise TransientError(
                    f"HTTP {exc.code}: {detail}",
                    status=exc.code,
                    retry_after=exc.headers.get("Retry-After") if exc.headers else None,
                ) from exc
            raise PermanentError(f"HTTP {exc.code}: {detail}", status=exc.code) from exc
        except TimeoutError as exc:  # read timeout: the request was sent
            raise TransientError(f"timeout: {exc}", sent=True) from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            sent = "timed out" in str(exc)
            raise TransientError(f"{type(exc).__name__}: {exc}", sent=sent) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise TransientError(f"unreadable response body: {raw[:200]!r}") from exc


class MockTransport:
    """A local backend for tests. `responder(body)` returns an assistant message dict ({"content": ...,
    "tool_calls": [...]}) or a full response dict (with "choices"), or raises TransientError/PermanentError.
    Usage is made up from the request size when the responder gives none."""

    endpoint = "mock://local"

    def __init__(self, responder):
        self.responder = responder
        self.calls = 0
        self.bodies = []
        self._lock = threading.Lock()

    def __call__(self, body):
        with self._lock:
            self.calls += 1
            self.bodies.append(body)
        out = self.responder(body)
        if "choices" in out:
            return out
        prompt = len(canonical(body["messages"])) // 4
        completion = len(canonical(out)) // 4
        finish = "tool_calls" if out.get("tool_calls") else "stop"
        return {
            "choices": [{"message": {"role": "assistant", **out}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        }


# --- budget and ledger


class Ledger:
    """JSONL ledger of live calls plus the budget reservations of calls in flight.

    Reservations are kept in `<ledger>.inflight.json` so that several processes sharing one ledger see each
    other's calls in flight; entries of processes that are gone are dropped."""

    def __init__(self, path, budget_usd):
        self.path = path
        self.budget_usd = float(budget_usd)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.Lock()
        self._offset = 0
        self._total = 0.0
        self._lock_path = path + ".lock"
        self._inflight_path = path + ".inflight.json"

    @contextlib.contextmanager
    def _locked(self):
        """The thread lock, then an exclusive file lock shared with other processes using this ledger."""
        with self._lock, open(self._lock_path, "a+") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _refresh(self):
        """Add the cost of rows appended since the last read (by any process)."""
        if not os.path.exists(self.path):
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            data = f.read()
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines():
            if line.strip():
                try:
                    self._total += float(json.loads(line).get("cost_usd") or 0.0)
                except ValueError:
                    pass
        self._offset += end

    def _read_inflight(self):
        try:
            with open(self._inflight_path, encoding="utf-8") as f:
                entries = json.load(f)
        except (OSError, ValueError):
            return {}
        alive = {}
        for key, entry in entries.items():
            try:
                os.kill(int(entry["pid"]), 0)
            except (OSError, ValueError, KeyError):
                continue
            alive[key] = entry
        return alive

    def _write_inflight(self, entries):
        tmp = f"{self._inflight_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f)
        os.replace(tmp, self._inflight_path)

    def spent(self):
        with self._locked():
            self._refresh()
            return self._total

    def reserve(self, usd):
        """Reserve `usd` for one attempt or raise BudgetExceeded. Returns the reservation id."""
        with self._locked():
            self._refresh()
            inflight = self._read_inflight()
            committed = self._total + sum(float(e["usd"]) for e in inflight.values())
            if committed + usd > self.budget_usd:
                raise BudgetExceeded(
                    f"budget ${self.budget_usd:.4f}: spent ${self._total:.4f}, in flight "
                    f"${committed - self._total:.4f}, this call could cost up to ${usd:.4f}"
                )
            rid = uuid.uuid4().hex
            inflight[rid] = {"pid": os.getpid(), "usd": usd}
            self._write_inflight(inflight)
            return rid

    def settle(self, rid, row=None):
        """Release a reservation and append the ledger row of the attempt, if it was billed."""
        with self._locked():
            if row is not None:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
            inflight = self._read_inflight()
            inflight.pop(rid, None)
            self._write_inflight(inflight)
            self._refresh()


# --- the client


class LLM:
    """Thread-safe chat client. One instance can be shared by many threads."""

    def __init__(
        self,
        *,
        budget_usd,
        ledger_path,
        cache_dir=None,
        transport=None,
        model=None,
        max_retries=5,
        backoff_s=2.0,
        price=None,
        sleep=time.sleep,
    ):
        self.model = model or config.MODEL
        self.transport = transport or HttpTransport()
        self.endpoint = getattr(self.transport, "endpoint", "unknown")
        self.ledger = Ledger(ledger_path, budget_usd)
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.price = price or config.PRICE
        self.sleep = sleep
        self._key_locks = {}
        self._key_locks_guard = threading.Lock()
        self._stats_lock = threading.Lock()
        self.stats = {
            "live_calls": 0,
            "cache_hits": 0,
            "cost_usd": 0.0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "retries": 0,
            "refused": 0,
        }

    # body and cache

    def body(
        self, messages, *, max_tokens=4096, tools=None, tool_choice=None, json_mode=False, temperature=0, extra=None
    ):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
            "reasoning": {"enabled": False},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        body.update(extra or {})
        return body

    def request_sha(self, body):
        return hashlib.sha256(canonical({"endpoint": self.endpoint, "body": body}).encode("utf-8")).hexdigest()

    def _cache_path(self, sha, variant):
        return os.path.join(self.cache_dir, sha[:2], f"{sha}_v{int(variant)}.json") if self.cache_dir else None

    def _key_lock(self, key):
        with self._key_locks_guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def spent(self):
        """The cost of all live calls recorded in the ledger (this process and any other sharing the file)."""
        return self.ledger.spent()

    # the call

    def chat(
        self,
        messages,
        *,
        purpose,
        max_tokens=4096,
        tools=None,
        tool_choice=None,
        json_mode=False,
        variant=0,
        temperature=0,
        extra=None,
    ):
        """One chat completion. Returns {content, tool_calls, message, finish_reason, usage, cost_usd, from_cache,
        request_sha, variant, latency_s, attempts}. Raises BudgetExceeded before sending when the worst case of
        the call could pass the cap, and LLMError when the endpoint fails after the retries."""
        body = self.body(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            json_mode=json_mode,
            temperature=temperature,
            extra=extra,
        )
        sha = self.request_sha(body)
        path = self._cache_path(sha, variant)
        with self._key_lock((sha, int(variant))):
            if path and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    stored = json.load(f)
                with self._stats_lock:
                    self.stats["cache_hits"] += 1
                return self._result(
                    stored["response"], sha, variant, from_cache=True, latency=0.0, attempts=0, cost=0.0
                )
            response, latency, attempts, cost = self._live(body, sha, variant, purpose)
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "request_sha": sha,
                            "variant": int(variant),
                            "purpose": purpose,
                            "model": self.model,
                            "response": response,
                        },
                        f,
                        ensure_ascii=False,
                    )
                os.replace(tmp, path)
            return self._result(response, sha, variant, from_cache=False, latency=latency, attempts=attempts, cost=cost)

    def _result(self, response, sha, variant, *, from_cache, latency, attempts, cost):
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = cost_of(response.get("usage") or {}, self.price)
        return {
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or [],
            "message": message,
            "finish_reason": choice.get("finish_reason"),
            "usage": {k: usage[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens")},
            "cost_usd": cost,
            "from_cache": from_cache,
            "request_sha": sha,
            "variant": int(variant),
            "latency_s": latency,
            "attempts": attempts,
        }

    def _live(self, body, sha, variant, purpose):
        drops = [(), ("response_format",), ("response_format", "reasoning_effort", "reasoning")]
        if "response_format" not in body:
            drops = [(), ("reasoning_effort", "reasoning")]
        attempt, drop_index, last = 0, 0, None
        while True:
            sent_body = {k: v for k, v in body.items() if k not in drops[drop_index]}
            worst = worst_case_usd(sent_body, self.price)
            try:
                rid = self.ledger.reserve(worst)
            except BudgetExceeded:
                with self._stats_lock:
                    self.stats["refused"] += 1
                raise
            attempt += 1
            t0 = time.monotonic()
            row = None
            try:
                response = self.transport(sent_body)
                if not isinstance(response, dict) or not response.get("choices"):
                    raise TransientError(f"response without choices: {str(response)[:200]}")
                latency = time.monotonic() - t0
                usage = cost_of(response.get("usage") or {}, self.price)
                row = {
                    "t": utc_now(),
                    "purpose": purpose,
                    "model": self.model,
                    "request_sha": sha,
                    "variant": int(variant),
                    "prompt_tokens": usage["prompt_tokens"],
                    "cached_tokens": usage["cached_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "cost_usd": usage["cost_usd"],
                    "latency_s": round(latency, 3),
                    "attempt": attempt,
                    "finish_reason": (response["choices"][0] or {}).get("finish_reason"),
                    "dropped_fields": list(drops[drop_index]),
                    "status": "ok",
                }
                if not response.get("usage"):  # an answer without usage: book the worst case
                    row.update(cost_usd=worst, status="no_usage_booked_worst_case")
                with self._stats_lock:
                    self.stats["live_calls"] += 1
                    self.stats["cost_usd"] += row["cost_usd"]
                    for k in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                        self.stats[k] += usage[k]
                return response, latency, attempt, row["cost_usd"]
            except PermanentError as exc:
                last = exc
                if exc.status in (400, 422) and drop_index + 1 < len(drops):
                    drop_index += 1
                    continue
                raise LLMError(f"{purpose}: {exc}") from exc
            except TransientError as exc:
                last = exc
                if exc.sent:
                    row = {
                        "t": utc_now(),
                        "purpose": purpose,
                        "model": self.model,
                        "request_sha": sha,
                        "variant": int(variant),
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "cost_usd": worst,
                        "latency_s": round(time.monotonic() - t0, 3),
                        "attempt": attempt,
                        "status": "timeout_booked_worst_case",
                        "error": str(exc)[:200],
                    }
                    with self._stats_lock:
                        self.stats["cost_usd"] += worst
                if attempt > self.max_retries:
                    raise LLMError(f"{purpose}: failed after {attempt} attempts: {last}") from exc
                with self._stats_lock:
                    self.stats["retries"] += 1
                delay = self.backoff_s * (2 ** (attempt - 1)) * (0.75 + 0.5 * random.random())
                try:
                    delay = max(delay, float(exc.retry_after)) if exc.retry_after else delay
                except ValueError:
                    pass
                self.ledger.settle(rid, row)
                rid = None
                self.sleep(min(delay, 60.0))
            finally:
                if rid is not None:
                    self.ledger.settle(rid, row)
