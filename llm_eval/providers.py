"""Provider interface, offline replay and optional REST adapters."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Callable
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError
from urllib.parse import quote
import json
import os
import math
import time
from .dataset import Case, parse_json

class ProviderError(Exception):
    def __init__(self, code: str, retryable: bool = False):
        super().__init__(code)
        self.code, self.retryable = code, retryable

@dataclass(frozen=True)
class Response:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ProviderError('empty_response')
        for count in (self.input_tokens, self.output_tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ProviderError('invalid_usage')

class Provider(Protocol):
    name: str
    model: str
    def generate(self, case: Case) -> Response: ...

class ReplayProvider:
    name = 'replay'
    def __init__(self, path: str | Path):
        self.model = Path(path).stem
        self.rows = parse_json(Path(path).read_text(encoding='utf-8'))
        if not isinstance(self.rows, dict) or any(not isinstance(v,str) for v in self.rows.values()):
            raise ValueError('replay must map case IDs to text')
    def generate(self, case):
        if case.id not in self.rows:
            raise ProviderError('missing_fixture')
        return Response(self.rows[case.id])

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_post(url, headers, payload, timeout):
    request = Request(url, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json', **headers}, method='POST')
    try:
        with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ProviderError('response_too_large')
        return parse_json(raw.decode('utf-8'))
    except HTTPError as exc:
        code = exc.code
        exc.close()
        raise ProviderError(f'http_{code}', code in (408,429,500,502,503,504)) from None
    except (URLError, TimeoutError, OSError):
        raise ProviderError('network_error', True) from None
    except (ValueError, UnicodeError, RecursionError):
        raise ProviderError('invalid_response') from None

class RestProvider:
    KEYS = {'openai':'OPENAI_API_KEY', 'anthropic':'ANTHROPIC_API_KEY', 'gemini':'GEMINI_API_KEY'}
    def __init__(self, name: str, model: str, *, timeout: float = 30, retries: int = 0, max_tokens: int = 1024, transport: Callable = http_post, sleep: Callable = time.sleep):
        if name not in self.KEYS or not model.strip():
            raise ValueError('supported provider and explicit model required')
        if not math.isfinite(timeout) or timeout <= 0 or type(retries) is not int or not 0 <= retries <= 3 or type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError('invalid provider limits')
        self.name, self.model = name, model
        self.timeout, self.retries, self.max_tokens = timeout, retries, max_tokens
        self.transport, self.sleep = transport, sleep
        self.key = os.environ.get(self.KEYS[name], '')
        if not self.key.strip():
            raise ValueError(f'set {self.KEYS[name]} before running live evaluation')

    def request(self, prompt):
        if self.name == 'openai':
            return ('https://api.openai.com/v1/chat/completions', {'Authorization':f'Bearer {self.key}'}, {'model':self.model,'messages':[{'role':'user','content':prompt}],'max_completion_tokens':self.max_tokens})
        if self.name == 'anthropic':
            return ('https://api.anthropic.com/v1/messages', {'x-api-key':self.key,'anthropic-version':os.getenv('ANTHROPIC_API_VERSION','2023-06-01')}, {'model':self.model,'max_tokens':self.max_tokens,'messages':[{'role':'user','content':prompt}]})
        model = self.model.removeprefix('models/')
        return (f'https://generativelanguage.googleapis.com/v1beta/models/{quote(model,safe="")}:generateContent', {'x-goog-api-key':self.key}, {'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'maxOutputTokens':self.max_tokens}})

    def decode(self, data):
        try:
            if self.name == 'openai':
                choice = data['choices'][0]
                if choice.get('finish_reason') not in (None,'stop'):
                    raise ProviderError('incomplete_response')
                message = choice['message']
                if message.get('refusal'):
                    raise ProviderError('model_refusal')
                usage = data.get('usage') or {}
                return Response(message['content'],usage.get('prompt_tokens'),usage.get('completion_tokens'))
            if self.name == 'anthropic':
                if data.get('stop_reason') not in (None,'end_turn','stop_sequence'):
                    raise ProviderError('incomplete_response')
                usage = data.get('usage') or {}
                return Response(''.join(b['text'] for b in data['content'] if b['type']=='text'),usage.get('input_tokens'),usage.get('output_tokens'))
            candidate = data['candidates'][0]
            if candidate.get('finishReason') not in (None,'STOP'):
                raise ProviderError('incomplete_response')
            usage = data.get('usageMetadata') or {}
            return Response(''.join(p['text'] for p in candidate['content']['parts'] if 'text' in p and not p.get('thought')),usage.get('promptTokenCount'),usage.get('candidatesTokenCount'))
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError('invalid_response') from None

    def generate(self, case):
        url, headers, body = self.request(case.prompt)
        for attempt in range(self.retries + 1):
            try:
                return self.decode(self.transport(url,headers,body,self.timeout))
            except ProviderError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                self.sleep(min(2 ** attempt, 4))
        raise AssertionError('unreachable')
