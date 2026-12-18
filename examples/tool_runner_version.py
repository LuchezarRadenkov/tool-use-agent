"""Същият агент, но SDK-то върти цикъла вместо нас (Tool Runner, beta).

Сравни с agent/loop.py: тук няма while цикъл, ръчно добавяне на tool_result и т.н.
@beta_tool прави JSON Schema от сигнатурата и docstring-а на функцията и валидира входа.
Плюс: много по-малко код. Минус: по-малко контрол (одобрение от човек, собствени
guardrails и логване се правят по-трудно) и зависимост от beta API.

    python examples/tool_runner_version.py "Колко е 17.5% от 2384?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anthropic import beta_tool

from agent import tools as T
from agent.loop import SYSTEM_PROMPT, get_client


@beta_tool
def calculator(expression: str) -> str:
    """Изчислява точно математически израз (+ - * / ** скоби, sqrt, log, sin, cos, pi, e).

    Args:
        expression: Математически израз в синтаксис на Python, напр. '(23.5 - 17.2) * 1.8 + 32'.
    """
    try:
        return T.calculator(expression)
    except T.ToolError as e:
        return f"Грешка: {e}"


@beta_tool
def get_weather(city: str, days: int = 2) -> str:
    """Текущо време и дневна прогноза до 7 дни за населено място.

    Args:
        city: Име на града, напр. 'София'.
        days: Брой дни прогноза (1-7). За 'утре' подай 2.
    """
    try:
        return T.get_weather(city, days)
    except T.ToolError as e:
        return f"Грешка: {e}"


@beta_tool
def get_current_datetime(timezone: str = "Europe/Sofia") -> str:
    """Текуща дата, час и ден от седмицата.

    Args:
        timezone: IANA часова зона, напр. 'Europe/Sofia'.
    """
    return T.get_current_datetime(timezone)


def ask(question: str, client=None) -> str:
    client = client or get_client()
    runner = client.beta.messages.tool_runner(
        model="claude-opus-5-5",
        max_tokens=16000,
        max_iterations=8,  # guardrail – същото като max_steps при нас
        system=SYSTEM_PROMPT,
        tools=[calculator, get_weather, get_current_datetime],
        messages=[{"role": "user", "content": question}],
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    final = None
    for message in runner:  # всяка итерация = един отговор на модела
        for b in message.content:
            if b.type == "tool_use":
                print(f"  🔧 {b.name}({b.input})")
        final = message
    return "".join(b.text for b in final.content if b.type == "text")


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "Колко е 17.5% от 2384 лв.?"))
