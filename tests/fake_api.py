"""Фалшив Claude API за тестове БЕЗ ключ и интернет.

Ползваме ИСТИНСКОТО anthropic SDK, но подменяме HTTP транспорта: всяка заявка
се записва (за да проверим формата ѝ), а отговорът идва от сценарий, който пишем
ние. Така тестваме цикъла детерминистично и безплатно.
"""
from __future__ import annotations

import itertools
import json

import anthropic
import httpx2

_ids = itertools.count(1)


def text(t: str) -> dict:
    return {"type": "text", "text": t}


def thinking() -> dict:
    # Opus 5.5 връща thinking блокове (по подразбиране с празен текст) – трябва да ги
    # връщаме обратно непроменени.
    return {"type": "thinking", "thinking": "", "signature": "sig-abc"}


def tool_use(name: str, inp: dict, id: str | None = None) -> dict:
    return {"type": "tool_use", "id": id or f"toolu_{next(_ids):04d}", "name": name, "input": inp}


def message(content: list[dict], stop_reason: str = "end_turn", input_tokens: int = 1000, output_tokens: int = 100,
            model: str = "claude-opus-5-5", cache_read: int = 0) -> dict:
    return {
        "id": f"msg_{next(_ids):04d}", "type": "message", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": cache_read},
    }


class FakeAPI:
    def __init__(self, script: list[dict] | None = None, responder=None):
        self.script = list(script or [])
        self.responder = responder  # alternative: function(request_json) -> message dict
        self.requests: list[dict] = []
        self.headers: list[dict] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        if self.responder:
            return httpx2.Response(200, json=self.responder(body))
        if not self.script:
            return httpx2.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "script empty"}})
        return httpx2.Response(200, json=self.script.pop(0))

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(api_key="test-key", base_url="http://fake.local", max_retries=0,
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(self._handle)))
