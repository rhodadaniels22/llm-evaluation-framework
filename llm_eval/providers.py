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

