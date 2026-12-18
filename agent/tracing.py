"""Наблюдаемост (observability): логване на всяка стъпка + броене на токени и цена.

В продукция агентите са "черни кутии", ако не логваш: кой инструмент с какъв вход
е извикан, колко е продължило, колко токена е струвало. Тук пазим всичко като
списък от събития (events), който може да се запише в JSONL файл и да се анализира
с pandas. Същата идея стои зад инструменти като LangSmith, Langfuse и OpenTelemetry.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# USD за 1 милион токена. Източник: ценоразписът на Anthropic (провери актуалните
# цени на https://platform.claude.com/docs/en/about-claude/pricing).
# cache_write = цена за запис в 5-минутния кеш (1.25 x input); cache_read = четене от кеша.
PRICES = {
    "claude-opus-5-5":   {"input": 4.00, "output": 20.00, "cache_write": 5.00,  "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50,  "cache_read": 0.10},
    "claude-haiku-5-5":  {"input": 0.10, "output": 0.50,  "cache_write": 0.125, "cache_read": 0.01},  # ДОПУСКАНЕ за кеша
}
WEB_SEARCH_USD_PER_REQUEST = 0.01  # ДОПУСКАНЕ: ~$10 на 1000 търсения; провери в ценоразписа


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    web_searches: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0

    def add_response(self, model: str, usage: Any) -> "Usage":
        """Добавя usage обекта от един отговор на API-то. Връща само делтата."""
        g = lambda name: getattr(usage, name, 0) or 0  # noqa: E731
        stu = getattr(usage, "server_tool_use", None)
        delta = Usage(
            input_tokens=g("input_tokens"), output_tokens=g("output_tokens"),
            cache_write_tokens=g("cache_creation_input_tokens"), cache_read_tokens=g("cache_read_input_tokens"),
            web_searches=(getattr(stu, "web_search_requests", 0) or 0) if stu else 0, llm_calls=1,
        )
        p = PRICES.get(model) or PRICES["claude-opus-5-5"]  # непознат модел -> консервативно по Opus цени
        delta.cost_usd = (
            delta.input_tokens * p["input"] + delta.output_tokens * p["output"]
            + delta.cache_write_tokens * p["cache_write"] + delta.cache_read_tokens * p["cache_read"]
        ) / 1e6 + delta.web_searches * WEB_SEARCH_USD_PER_REQUEST
        self.merge(delta)
        return delta

    def merge(self, other: "Usage") -> None:
        for f in ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "web_searches", "llm_calls"):
            setattr(self, f, getattr(self, f) + getattr(other, f))
        self.cost_usd += other.cost_usd

    def summary(self) -> str:
        return (f"{self.llm_calls} LLM извиквания | вход {self.input_tokens:,} (+кеш запис {self.cache_write_tokens:,}, "
                f"кеш четене {self.cache_read_tokens:,}) | изход {self.output_tokens:,} | ~${self.cost_usd:.4f}")


@dataclass
class Tracer:
    verbose: bool = True
    events: list[dict] = field(default_factory=list)

    def log(self, kind: str, **data: Any) -> dict:
        ev = {"ts": round(time.time(), 3), "kind": kind, **data}
        self.events.append(ev)
        if self.verbose:
            print(self._fmt(ev))
        return ev

    @staticmethod
    def _short(x: Any, n: int = 160) -> str:
        s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
        return s if len(s) <= n else s[: n - 1] + "…"

    def _fmt(self, ev: dict) -> str:
        k = ev["kind"]
        if k == "user":
            return f"\n👤 {ev['text']}"
        if k == "llm_call":
            return (f"🧠 стъпка {ev['step']}: stop_reason={ev['stop_reason']} | {ev['duration_ms']} ms | "
                    f"in={ev['input_tokens']} out={ev['output_tokens']} | ${ev['cost_usd']:.4f}"
                    + (f" | моделът каза: {self._short(ev['text'], 120)}" if ev.get("text") else ""))
        if k == "tool_call":
            return f"   🔧 {ev['name']}({self._short(ev['input'])})"
        if k == "tool_result":
            mark = "❌" if ev["is_error"] else "✅"
            return f"   {mark} {ev['name']} → {self._short(ev['output'])} ({ev['duration_ms']} ms)"
        if k == "server_tool":
            return f"   🌐 [сървърен] {ev['name']}({self._short(ev['input'])})"
        if k == "final":
            return f"🏁 край ({ev['stop']}) – {ev['usage']}"
        if k == "guardrail":
            return f"🛑 guardrail: {ev['reason']}"
        return f"• {k}: {self._short({x: y for x, y in ev.items() if x not in ('ts', 'kind')})}"

    def save_jsonl(self, path: str | Path) -> None:
        with open(path, "a", encoding="utf-8") as f:
            for ev in self.events:
                f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
