"""Малък eval набор: как разбираме дали агентът работи (и дали промяна го подобрява).

При агентите проверяваме не само финалния отговор, но и ТРАЕКТОРИЯТА:
  * извика ли нужните инструменти?          (expected_tools)
  * не извика ли излишни/опасни?             (forbidden_tools)
  * съдържа ли отговорът ключов факт?        (must_contain – поне един от вариантите)
  * колко стъпки, токени, $ и секунди струва? (ефективност)

Проверките са детерминистични (без LLM-съдия), затова са евтини и стабилни.
Следваща стъпка: LLM-as-judge за качество на текста.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class EvalCase:
    id: str
    question: str
    expected_tools: set[str] = field(default_factory=set)   # трябва да са извикани (поне веднъж)
    forbidden_tools: set[str] = field(default_factory=set)  # не трябва да са извиквани
    must_contain: list[str] = field(default_factory=list)   # regex; стига един да съвпадне
    max_steps: int = 6
    needs_network: bool = False                              # зависи от Open-Meteo / Wikipedia


EVAL_SET: list[EvalCase] = [
    # --- калкулатор: точни отговори, проверими офлайн
    EvalCase("calc_basic", "Колко е 17.5% от 2384 лв.?", {"calculator"}, must_contain=[r"417[.,]2"]),
    EvalCase("calc_multi", "Ако спестявам по 350 лв. месечно в продължение на 3 години и 4 месеца, колко ще събера?",
             {"calculator"}, must_contain=[r"14[\s ,.]?000"]),
    EvalCase("calc_compound", "Влагам 10000 лв. при 4.5% годишна сложна лихва за 7 години. Колко ще имам накрая (до стотинка)?",
             {"calculator"}, must_contain=[r"13[\s ,.]?608[.,]6\d"]),
    EvalCase("calc_parallel", "Колко е sqrt(2) и колко е 2 на степен 0.5? Еднакви ли са?",
             {"calculator"}, must_contain=[r"1[.,]414"]),
    # --- дата: моделът не знае коя дата е днес
    EvalCase("date_today", "Кой ден от седмицата е днес в София?", {"get_current_datetime"},
             must_contain=[r"понеделник|вторник|сряда|четвъртък|петък|събота|неделя"]),
    # --- без инструменти: агентът не трябва да "прекалява"
    EvalCase("no_tool_greeting", "Здрасти! Как си?", forbidden_tools={"calculator", "get_weather", "wikipedia_search"},
             max_steps=1),
    EvalCase("no_tool_concept", "С едно изречение: какво е overfitting?",
             forbidden_tools={"calculator", "get_weather", "get_current_datetime"}, max_steps=3),
    # --- време (Open-Meteo)
    EvalCase("weather_one", "Какво ще е времето утре в Пловдив?", {"get_weather"},
             must_contain=[r"°|градус"], needs_network=True),
    EvalCase("weather_compare", "Къде ще е по-топло утре следобед – във Варна или в София? С колко градуса?",
             {"get_weather"}, must_contain=[r"Варна|София"], needs_network=True),
    EvalCase("weather_bad_city", "Какво е времето в град Ксилофонобург?", {"get_weather"},
             must_contain=[r"не (намерих|открих|успях)|няма|не съществува|не можах"], needs_network=True),
    # --- Wikipedia
    EvalCase("wiki_fact", "В коя година е основан Софийският университет?", {"wikipedia_search"},
             must_contain=[r"1888"], needs_network=True),
    # --- комбинация от инструменти (multi-step)
    EvalCase("wiki_plus_calc", "Колко години са минали от основаването на Софийския университет до 2026 г.?",
             {"calculator"}, must_contain=[r"138"], needs_network=True, max_steps=6),
    # --- записки от курса (ако инструментът е включен)
    EvalCase("notes_keras", "Според моите записки от курса, кои са трите начина за изграждане на модел в Keras?",
             {"search_course_notes"}, must_contain=[r"[Ss]equential", r"[Ff]unctional"]),
]


def check(case: EvalCase, result) -> dict:
    called = {c["name"] for c in result.tool_calls}
    missing = case.expected_tools - called
    forbidden = case.forbidden_tools & called
    text_ok = (not case.must_contain) or any(re.search(p, result.text, re.I) for p in case.must_contain)
    steps_ok = result.steps <= case.max_steps
    passed = not missing and not forbidden and text_ok and steps_ok and result.stop == "end_turn"
    reasons = []
    if missing: reasons.append(f"не извика {sorted(missing)}")
    if forbidden: reasons.append(f"излишно извика {sorted(forbidden)}")
    if not text_ok: reasons.append("липсва очакван факт")
    if not steps_ok: reasons.append(f"{result.steps} стъпки > {case.max_steps}")
    if result.stop != "end_turn": reasons.append(f"stop={result.stop}")
    return {
        "id": case.id, "pass": passed, "why": "; ".join(reasons), "steps": result.steps,
        "tools": ",".join(c["name"] for c in result.tool_calls), "in_tok": result.usage.input_tokens + result.usage.cache_read_tokens + result.usage.cache_write_tokens,
        "out_tok": result.usage.output_tokens, "cost_usd": round(result.usage.cost_usd, 4), "sec": result.duration_s,
    }


def run_evals(make_agent: Callable[[], object], cases: list[EvalCase] | None = None, skip_network: bool = False,
              only_available_tools: bool = True):
    """make_agent() връща НОВ агент за всеки случай – иначе историята от един случай влияе на следващия."""
    rows = []
    for case in cases or EVAL_SET:
        agent = make_agent()
        if skip_network and case.needs_network:
            continue
        if only_available_tools and not case.expected_tools <= set(agent.tools):
            continue
        agent.max_steps = max(agent.max_steps, case.max_steps)
        try:
            rows.append(check(case, agent.run(case.question)))
        except Exception as e:
            rows.append({"id": case.id, "pass": False, "why": f"exception {type(e).__name__}: {e}"})
    try:
        import pandas as pd
        df = pd.DataFrame(rows)
        if len(df):
            print(f"\nУспеваемост: {df['pass'].mean():.0%} ({df['pass'].sum()}/{len(df)}) | "
                  f"общо ${df.get('cost_usd', pd.Series([0])).sum():.4f}")
        return df
    except ImportError:
        return rows
