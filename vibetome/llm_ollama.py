"""Ollama backend for the emotion annotation pass.

This is the only module that talks to an LLM. To use another engine, write a class with
the same three members and pass an instance to annotations.annotate_book():

    name: str                                   short engine id, recorded in the sidecar
    describe() -> dict                          settings recorded in the sidecar
    check() -> None                             raise LLMUnavailable if it can't be used
    chat_json(system, user, schema, max_tokens=None) -> str
                                                return the model's raw JSON text; max_tokens caps
                                                the answer (callers size it to what they expect)

Uses only the standard library (urllib), so it adds no dependency.
"""
import json
import os
import urllib.error
import urllib.request

DEFAULT_URL = 'http://localhost:11434'
DEFAULT_MODEL = 'qwen2.5:7b-instruct'


class LLMError(RuntimeError):
    """A single request failed (timeout, HTTP error, bad response). Retry or fall back."""


class LLMUnavailable(LLMError):
    """The server or model can't be used at all. Abort the pass rather than fall back
    to neutral for every paragraph."""


class OllamaEngine:
    name = 'ollama'

    # Ollama's default context can be as small as 2048-4096 tokens, and it silently drops the start
    # of a longer prompt (the system prompt). Casting sends long speaker lists, so set it explicitly;
    # one value for every call, because changing it makes Ollama reload the model.
    NUM_CTX = 8192
    # Without a cap a model can ramble on some prompts (repeating spans, never closing the JSON) until
    # the request times out: one night-long annotation run lost 3.5 hours that way. A capped answer
    # that runs out ends in seconds and is retried. The timeout then only has to cover loading the
    # model plus generating max_tokens at a slow 10 tokens/s.
    DEFAULT_MAX_TOKENS = 2048
    LOAD_SECONDS = 120

    def __init__(self, url=None, model=None, temperature=0.2, timeout=None, keep_alive="30m", num_ctx=NUM_CTX):
        self.url = (url or os.environ.get('OLLAMA_URL') or DEFAULT_URL).rstrip('/')
        self.model = model or os.environ.get('OLLAMA_MODEL') or DEFAULT_MODEL
        self.temperature = temperature
        self.timeout = timeout or 300  # for requests without an answer to generate
        self.fixed_timeout = timeout
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx

    def unload(self):
        """Free the model's GPU memory now instead of after keep_alive, so the GPU can be used for
        voices. Only asks when the model is loaded: an unload request for a model that isn't
        loaded would load it first. Returns True if it was unloaded."""
        try:
            loaded = self._request('/api/ps', timeout=10).get('models') or []
            if not any(m.get('name') == self.model or m.get('model') == self.model for m in loaded):
                return False
            self._request('/api/generate', {'model': self.model, 'keep_alive': 0}, timeout=60)
            return True
        except Exception:
            return False  # never fail a run over this

    def describe(self):
        return {'name': self.name, 'url': self.url, 'model': self.model, 'temperature': self.temperature}

    def _request(self, path, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(self.url + path, data=data, method='GET' if data is None else 'POST',
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf-8', errors='replace')[:300]
            if e.code == 404 and 'not found' in body.lower():
                raise LLMUnavailable(f'Ollama model {self.model!r} not found at {self.url}. '
                                     f'Pull it with: ollama pull {self.model}') from e
            raise LLMError(f'Ollama HTTP {e.code}: {body}') from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (ConnectionRefusedError, OSError)) and not isinstance(e.reason, TimeoutError):
                raise LLMUnavailable(f'Cannot reach Ollama at {self.url}: {e.reason}') from e
            raise LLMError(f'Ollama request failed: {e.reason}') from e
        except TimeoutError as e:
            raise LLMError(f'Ollama request timed out after {timeout or self.timeout}s') from e
        except json.JSONDecodeError as e:
            raise LLMError(f'Ollama returned invalid JSON: {e}') from e

    def list_models(self):
        return [m['name'] for m in self._request('/api/tags', timeout=10).get('models', [])]

    def check(self):
        models = self.list_models()
        wanted = {self.model, self.model + ':latest'} if ':' not in self.model else {self.model}
        if not wanted & set(models):
            raise LLMUnavailable(f'Ollama model {self.model!r} not found at {self.url} '
                                 f'(available: {", ".join(models) or "none"}). Pull it with: ollama pull {self.model}')

    def timeout_for(self, max_tokens):
        return self.fixed_timeout or self.LOAD_SECONDS + max_tokens // 10

    def chat_json(self, system, user, schema, max_tokens=None):
        limit = max(64, int(max_tokens or self.DEFAULT_MAX_TOKENS))
        resp = self._request('/api/chat', {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'format': schema,
            'stream': False,
            'keep_alive': self.keep_alive,
            'options': {'temperature': self.temperature, 'num_ctx': self.num_ctx, 'num_predict': limit},
        }, timeout=self.timeout_for(limit))
        if resp.get('done_reason') == 'length':
            raise LLMError(f'the answer ran past {limit} tokens (the model rambled)')
        content = (resp.get('message') or {}).get('content')
        if not isinstance(content, str):
            raise LLMError('Ollama response has no message content')
        return content
