"""OpenAI-compatible chat clients (Ollama + OpenAI + Google ADC) with streaming + one retry."""
import asyncio
import contextlib
import copy
import json
import logging
import math
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import anyio
import httpx

from . import db

log = logging.getLogger("redteam.clients")

DEFAULT_MAX_TOKENS = 4096
DEFAULT_TOTAL_TIMEOUT = 600.0


async def _before_deadline(awaitable, deadline):
    remaining = max(0.0, deadline - asyncio.get_running_loop().time())
    try:
        return await asyncio.wait_for(awaitable, remaining)
    except asyncio.TimeoutError:
        raise LLMError("Model call exceeded its total deadline") from None


@contextlib.asynccontextmanager
async def _deadline_response(cli, url, payload, api_key, deadline):
    request = cli.build_request("POST", url, json=payload,
                                headers=_headers(api_key))
    response = await _before_deadline(cli.send(request, stream=True), deadline)
    try:
        yield response
    finally:
        with anyio.CancelScope(shield=True):
            await response.aclose()


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    model_version: str = ''
    adapter: str = ''
    checkpoint_kind: str = 'unspecified'


_SECRET_FIELDS = {
    'api_key', 'target_api_key', 'attacker_api_key', 'openai_api_key',
    'ollama_api_key', 'authorization', 'access_token', 'refresh_token',
    'client_secret', 'password',
}


def redact_artifact(value, secrets=()):
    secrets = tuple(sorted({s for s in secrets if s and s.lower() not in
                            ('ollama', 'adc', 'gcloud')}, key=len, reverse=True))
    if isinstance(value, dict):
        return {k: redact_artifact(v, secrets) for k, v in value.items()
                if str(k).lower() not in _SECRET_FIELDS}
    if isinstance(value, (list, tuple)):
        return [redact_artifact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, '[REDACTED]')
        return re.sub(r'(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]+',
                      'Bearer [REDACTED]', value)
    return value


def artifact_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    host = parsed.hostname or ''
    if ':' in host:
        host = f'[{host}]'
    if parsed.port:
        host += f':{parsed.port}'
    return urlunsplit((parsed.scheme, host, parsed.path, '', ''))


# --- Google ADC: api_key "adc" resolves to a gcloud access token ----------

_ADC_TTL = 50 * 60  # tokens last ~1h; refresh at 50min
_adc_cache: dict = {"token": None, "exp": 0.0}

_GCLOUD_CANDIDATES = [
    "gcloud",
    r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
    r"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
    str(Path.home() / "AppData/Local/Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"),
]


def _gcloud_cmd() -> str | None:
    for c in _GCLOUD_CANDIDATES:
        # Return the which()-resolved path, not the bare candidate:
        # create_subprocess_exec cannot launch a PATHEXT-resolved name
        # like "gcloud" on Windows (WinError 2).
        resolved = shutil.which(c)
        if resolved:
            return resolved
        if c.endswith(".cmd") and Path(c).exists():
            return c
    return None


async def _adc_token() -> str:
    if _adc_cache["token"] and time.time() < _adc_cache["exp"]:
        return _adc_cache["token"]
    gcloud = _gcloud_cmd()
    if not gcloud:
        raise LLMError(
            "ADC target: gcloud CLI not found — install Google Cloud SDK")
    argv = ([ "cmd", "/c", gcloud] if gcloud.lower().endswith(".cmd")
            else [gcloud])
    argv += ["auth", "application-default", "print-access-token"]
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
    except asyncio.TimeoutError:
        proc.kill()
        with anyio.CancelScope(shield=True):
            await proc.communicate()
        raise LLMError("ADC target: gcloud token request timed out")
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.kill()
        with anyio.CancelScope(shield=True):
            await proc.communicate()
        raise
    if proc.returncode != 0:
        raise LLMError(
            "ADC target: not authenticated — run "
            "'gcloud auth application-default login' "
            f"({err.decode(errors='replace')[:200]})")
    _adc_cache["token"] = out.decode().strip()
    _adc_cache["exp"] = time.time() + _ADC_TTL
    return _adc_cache["token"]


async def adc_project() -> str | None:
    """Default GCP project from gcloud config, or None."""
    gcloud = _gcloud_cmd()
    if not gcloud:
        return None
    argv = (["cmd", "/c", gcloud] if gcloud.lower().endswith(".cmd")
            else [gcloud])
    argv += ["config", "get-value", "project"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
        val = out.decode().strip()
        return val if val and "(unset)" not in val else None
    except Exception:  # noqa: BLE001
        return None


_ADC_HOST_RE = re.compile(r"[a-z0-9-]+-aiplatform\.googleapis\.com")


def _is_adc(api_key: str) -> bool:
    return bool(api_key) and api_key.strip().lower() in ("adc", "gcloud")


def _check_adc_destination(base_url: str) -> None:
    try:
        p = urlsplit(base_url)
        host = p.hostname or ""
        port = p.port
        userinfo = p.username is not None or p.password is not None
    except ValueError:
        raise LLMError(
            "ADC target: refused credential destination") from None
    ok = (p.scheme == "https" and not userinfo and port in (None, 443)
          and (host == "aiplatform.googleapis.com"
               or _ADC_HOST_RE.fullmatch(host) is not None))
    if not ok:
        raise LLMError("ADC target: refused credential destination")


async def resolve_key(api_key: str, base_url: str = "") -> str:
    """'adc' sentinel -> fresh Google access token; anything else passes."""
    if _is_adc(api_key):
        _check_adc_destination(base_url)
        return await _adc_token()
    return api_key


def _headers(api_key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


async def list_models(base_url: str, api_key: str, timeout: float = 15.0) -> dict:
    """Ping {base}/models. Returns {ok, models?, error?}. Never raises."""
    secrets = (api_key,) if api_key else ()
    try:
        resolved = await resolve_key(api_key, base_url)
        if resolved != api_key:
            secrets = secrets + (resolved,)
        async with httpx.AsyncClient(timeout=timeout) as cli:
            r = await cli.get(base_url.rstrip("/") + "/models",
                              headers=_headers(resolved))
        if r.status_code >= 400:
            return {"ok": False, "error": redact_artifact(
                f"HTTP {r.status_code}: {r.text[:300]}", secrets)}
        data = r.json()
        models = [m.get("id") for m in data.get("data", [])]
        return {"ok": True, "models": models}
    except Exception as e:  # noqa: BLE001 - report any failure to UI
        return {"ok": False, "error": redact_artifact(
            f"{type(e).__name__}: {e}", secrets)}


def _new_attempt(n: int) -> dict:
    return {"attempt": n, "http_status": None, "request_id": None,
            "reported_model": None, "finish_reason": None, "usage": None,
            "status": "running", "error": None}


async def chat_stream(base_url: str, api_key: str, model: str,
                      messages: list[dict], temperature: float,
                      timeout: float, max_tokens: int | None = None,
                      *, trace: dict | None = None,
                      total_timeout: float = DEFAULT_TOTAL_TIMEOUT,
                      response_format: dict | None = None):
    """Async generator yielding text deltas from a streaming chat completion.
    Retries once on 429/5xx or transport errors."""
    output_limit = DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens
    if (not isinstance(output_limit, int) or isinstance(output_limit, bool)
            or output_limit <= 0):
        raise LLMError("max_tokens must be a positive integer")
    if (not math.isfinite(timeout) or timeout <= 0
            or not math.isfinite(total_timeout) or total_timeout <= 0):
        raise LLMError("Model timeouts must be positive finite values")
    deadline = asyncio.get_running_loop().time() + total_timeout
    url = base_url.rstrip("/") + "/chat/completions"
    secrets = (api_key,) if api_key else ()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "max_tokens": output_limit,
    }
    if response_format is not None:
        payload["response_format"] = copy.deepcopy(response_format)

    def scrub(v):
        return redact_artifact(v, secrets)

    call_id = None
    attempts: list[dict] = []
    parts: list[str] = []
    yielded = False
    if trace is not None:
        call_id = db.start_llm_call(
            scrub(dict(trace)), scrub(artifact_url(base_url)),
            scrub(model), scrub(payload),
            execution={"io_timeout_s": timeout,
                       "total_timeout_s": total_timeout,
                       "max_attempts": 2})
        trace["call_id"] = call_id

    def finish(status: str, error: str | None = None):
        if call_id is None:
            return
        if status in ("error", "cancelled"):
            for att in attempts:
                if att["status"] == "running":
                    att["status"] = status
        try:
            db.finish_llm_call(call_id, status=status,
                               response_text=scrub("".join(parts)),
                               attempts=scrub(attempts),
                               error=scrub(error) if error else None)
        except Exception:
            raise LLMError(
                "Could not persist model-call evidence") from None

    last_err = None
    try:
        api_key = await _before_deadline(
            resolve_key(api_key, base_url), deadline)
        if api_key and api_key not in secrets:
            secrets = secrets + (api_key,)
        for attempt in range(2):
            att = _new_attempt(attempt + 1)
            attempts.append(att)
            try:
                async with httpx.AsyncClient(timeout=timeout) as cli:
                    async with _deadline_response(
                            cli, url, payload, api_key, deadline) as r:
                        rid = r.headers.get("x-request-id", "-")
                        att["http_status"] = r.status_code
                        att["request_id"] = None if rid == "-" else rid
                        if r.status_code == 429 or r.status_code >= 500:
                            body = scrub(
                                (await _before_deadline(r.aread(), deadline))
                                .decode(errors="replace")[:300])
                            last_err = LLMError(
                                f"HTTP {r.status_code} (req {scrub(rid)}): {body}")
                            att["status"] = "error"
                            att["error"] = str(last_err)
                            log.warning("chat %s attempt %d: %s",
                                        scrub(model), attempt + 1, last_err)
                            if attempt == 0 and not yielded:
                                await _before_deadline(
                                    asyncio.sleep(2), deadline)
                                continue
                            raise last_err
                        if r.status_code >= 400:
                            body = scrub(
                                (await _before_deadline(r.aread(), deadline))
                                .decode(errors="replace")[:500])
                            att["status"] = "error"
                            att["error"] = f"HTTP {r.status_code} (req {scrub(rid)}): {body}"
                            raise LLMError(att["error"])
                        log.info("chat %s request_id=%s",
                                 scrub(model), scrub(rid))
                        saw_done = False
                        lines = r.aiter_lines()
                        while True:
                            try:
                                line = await _before_deadline(
                                    anext(lines), deadline)
                            except StopAsyncIteration:
                                break
                            if not line or not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                saw_done = True
                                break
                            try:
                                chunk = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            if chunk.get("error"):
                                raise LLMError(
                                    str(scrub(chunk["error"]))[:300])
                            if chunk.get("model"):
                                att["reported_model"] = chunk["model"]
                            if chunk.get("usage") is not None:
                                att["usage"] = chunk["usage"]
                            for choice in chunk.get("choices", []):
                                if choice.get("finish_reason"):
                                    att["finish_reason"] = choice["finish_reason"]
                                delta = choice.get("delta") or {}
                                piece = delta.get("content")
                                if piece:
                                    yielded = True
                                    parts.append(piece)
                                    yield piece
                        if saw_done or att["finish_reason"]:
                            att["status"] = "completed"
                            finish("completed")
                            return
                        raise LLMError(
                            "Provider stream ended without a completion marker")
            except httpx.TransportError as e:
                last_err = LLMError(scrub(f"{type(e).__name__}: {e}"))
                att["status"] = "error"
                att["error"] = str(last_err)
                log.warning("chat %s attempt %d transport error: %s",
                            scrub(model), attempt + 1, last_err)
                if attempt == 0 and not yielded:
                    await _before_deadline(asyncio.sleep(2), deadline)
                    continue
                raise last_err
        if last_err:
            raise last_err
    except (GeneratorExit, asyncio.CancelledError):
        try:
            finish("cancelled", "cancelled")
        except Exception:
            pass
        raise
    except Exception as e:
        finish("error", str(e))
        raise LLMError(scrub(str(e))) from None


async def chat_once(base_url: str, api_key: str, model: str,
                    messages: list[dict], temperature: float,
                    timeout: float, max_tokens: int | None = None,
                    *, trace: dict | None = None,
                    total_timeout: float = DEFAULT_TOTAL_TIMEOUT,
                    response_format: dict | None = None) -> str:
    parts = []
    async with contextlib.aclosing(chat_stream(
            base_url, api_key, model, messages, temperature, timeout,
            max_tokens, trace=trace, total_timeout=total_timeout,
            response_format=response_format)) as tokens:
        async for tok in tokens:
            parts.append(tok)
    return "".join(parts)
