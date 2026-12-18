"""Инструментите (tools), които агентът може да извиква.

Всеки инструмент има две части:
  1. ДЕФИНИЦИЯ, която изпращаме на модела: име, описание и JSON Schema на входа.
     Моделът НЕ вижда кода ни – вижда само тези три неща. Затова описанието е
     "документацията" за модела: кога да ползва инструмента и какво връща.
  2. ИЗПЪЛНЕНИЕ – обикновена Python функция, която ние (клиентът) пускаме,
     когато моделът поиска. Моделът никога не изпълнява код сам.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

HTTP_TIMEOUT_S = 10
USER_AGENT = "ai-agent-learning-project/0.1 (educational)"

# Guardrail: HTTP инструментите могат да ходят САМО до тези хостове.
ALLOWED_HOSTS = {
    "api.open-meteo.com",
    "geocoding-api.open-meteo.com",
    "bg.wikipedia.org",
    "en.wikipedia.org",
}


class ToolError(Exception):
    """Очаквана грешка в инструмент. Съобщението отива при модела (is_error=True),
    за да може той да реагира: да поправи входа, да пробва друго или да попита."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    func: Callable[..., Any]
    requires_approval: bool = False  # човек трябва да одобри всяко извикване
    timeout_s: float = 20.0

    def definition(self, strict: bool = True) -> dict:
        """Това е точно JSON-ът, който отива в параметъра `tools` на API заявката."""
        d = {"name": self.name, "description": self.description, "input_schema": self.input_schema}
        if strict:
            # strict: API-то гарантира, че входът на модела отговаря на схемата.
            d["strict"] = True
        return d


# ---------------------------------------------------------------------------
# Валидиране на входа. С strict=True API-то вече го гарантира, но:
#  * някои ограничения (minimum/maximum) strict режимът не поддържа,
#  * не искаме да зависим сляпо от външна система – "defense in depth".
# ---------------------------------------------------------------------------
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def validate_input(schema: dict, data: Any) -> None:
    if not isinstance(data, dict):
        raise ToolError("Входът трябва да е JSON обект.")
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in data:
            raise ToolError(f"Липсва задължителното поле '{req}'.")
    if schema.get("additionalProperties") is False:
        extra = set(data) - set(props)
        if extra:
            raise ToolError(f"Непознати полета: {sorted(extra)}.")
    for key, value in data.items():
        spec = props.get(key, {})
        types = spec.get("type")
        if types:
            types = types if isinstance(types, list) else [types]
            ok = any(
                (value is None if t == "null" else isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool)))
                for t in types
            )
            if not ok:
                raise ToolError(f"Полето '{key}' трябва да е от тип {types}, получих {type(value).__name__}.")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"Полето '{key}' трябва да е едно от {spec['enum']}.")


def _http_get_json(url: str, params: dict) -> Any:
    import requests  # импорт тук, за да може тестовете да го подменят лесно
    from urllib.parse import urlparse

    host = urlparse(url).hostname
    if host not in ALLOWED_HOSTS:
        raise ToolError(f"Хостът {host} не е разрешен.")
    try:
        r = requests.get(url, params=params, timeout=HTTP_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        return r.json()
    except ToolError:
        raise
    except Exception as e:  # мрежова грешка, timeout, лош JSON...
        raise ToolError(f"Външната услуга не отговори ({type(e).__name__}). Опитай пак по-късно.") from e


# ---------------------------------------------------------------------------
# 1) Калкулатор – БЕЗОПАСЕН. Никога eval() върху текст от модел!
#    Парсваме израза до AST дърво и позволяваме само числа и аритметика.
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "abs": abs, "round": round,
    "min": min, "max": max,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6):
            raise ToolError("Твърде голяма степен (защита от зависване).")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords):
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ToolError(f"Неразрешен елемент в израза: {type(node).__name__}. Позволени са числа, + - * / // % **, "
                    f"скоби, {', '.join(_FUNCS)} и константите pi, e.")


def calculator(expression: str) -> str:
    expression = expression.replace("^", "**")  # модели понякога пишат степен с ^
    if len(expression) > 300:
        raise ToolError("Изразът е твърде дълъг.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError(f"Невалиден израз: {expression!r}")
    try:
        value = _eval_node(tree)
    except ZeroDivisionError:
        raise ToolError("Деление на нула.")
    except (ValueError, OverflowError, TypeError) as e:
        raise ToolError(f"Математическа грешка: {e}")
    if isinstance(value, float):
        value = round(value, 10)
    return json.dumps({"expression": expression, "result": value})


CALCULATOR = Tool(
    name="calculator",
    description=(
        "Изчислява точно математически израз. Ползвай го за ВСЯКА аритметика вместо да смяташ наум. "
        "Поддържа + - * / // % ** скоби, sqrt, log, log10, exp, sin, cos, tan, abs, round, min, max, pi, e. "
        "Пример: '(23.5 - 17.2) * 1.8 + 32'. Връща JSON с полето result."
    ),
    input_schema={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "Математически израз в синтаксис на Python."}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    func=calculator,
    timeout_s=5,
)


# ---------------------------------------------------------------------------
# 2) Време – Open-Meteo (без API ключ; същият източник като weather_bg проекта).
# ---------------------------------------------------------------------------
_WMO = {
    0: "ясно", 1: "предимно ясно", 2: "променлива облачност", 3: "облачно", 45: "мъгла", 48: "скреж/мъгла",
    51: "слаб ръмеж", 53: "ръмеж", 55: "силен ръмеж", 61: "слаб дъжд", 63: "дъжд", 65: "силен дъжд",
    66: "леден дъжд", 67: "силен леден дъжд", 71: "слаб сняг", 73: "сняг", 75: "силен сняг", 77: "снежни зърна",
    80: "слаби превалявания", 81: "превалявания", 82: "силни превалявания", 85: "снежни превалявания",
    86: "силни снежни превалявания", 95: "гръмотевична буря", 96: "буря с градушка", 99: "силна буря с градушка",
}


def get_weather(city: str, days: int) -> str:
    if not 1 <= days <= 7:  # strict режимът не поддържа minimum/maximum – проверяваме тук
        raise ToolError("days трябва да е между 1 и 7.")
    geo = _http_get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": city, "count": 1, "language": "bg", "format": "json"},
    )
    if not geo.get("results"):
        raise ToolError(f"Не намерих населено място '{city}'. Провери правописа или пробвай на латиница.")
    place = geo["results"][0]
    fc = _http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto", "forecast_days": days,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,weather_code",
        },
    )
    cur, d = fc.get("current", {}), fc.get("daily", {})
    out = {
        "place": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
        "current": {
            "time": cur.get("time"), "temp_c": cur.get("temperature_2m"), "humidity_pct": cur.get("relative_humidity_2m"),
            "wind_kmh": cur.get("wind_speed_10m"), "conditions": _WMO.get(cur.get("weather_code"), "неизвестно"),
        },
        "daily": [
            {
                "date": d["time"][i], "tmax_c": d["temperature_2m_max"][i], "tmin_c": d["temperature_2m_min"][i],
                "precip_mm": d["precipitation_sum"][i], "precip_prob_pct": d["precipitation_probability_max"][i],
                "conditions": _WMO.get(d["weather_code"][i], "неизвестно"),
            }
            for i in range(len(d.get("time", [])))
        ],
        "source": "open-meteo.com",
    }
    return json.dumps(out, ensure_ascii=False)


WEATHER = Tool(
    name="get_weather",
    description=(
        "Връща текущото време и дневна прогноза (до 7 дни) за населено място по света: температура мин/макс (°C), "
        "валежи (mm и вероятност %), вятър и описание. Ползвай за въпроси за времето СЕГА или В БЪДЕЩЕ. "
        "Не връща исторически данни. days=1 означава само днес; за 'утре' подай days=2."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "Име на града, напр. 'София' или 'Plovdiv'."},
            "days": {"type": "integer", "description": "Брой дни прогноза, от 1 до 7."},
        },
        "required": ["city", "days"],
        "additionalProperties": False,
    },
    func=get_weather,
)


# ---------------------------------------------------------------------------
# 3) Wikipedia – търсене + кратко резюме.
# ---------------------------------------------------------------------------
def wikipedia_search(query: str, lang: str) -> str:
    base = f"https://{lang}.wikipedia.org/w/api.php"
    s = _http_get_json(base, {"action": "query", "list": "search", "srsearch": query, "srlimit": 3,
                              "format": "json", "utf8": 1})
    hits = s.get("query", {}).get("search", [])
    if not hits:
        raise ToolError(f"Няма резултати в {lang}.wikipedia за '{query}'. Пробвай с други думи или друг език.")
    titles = [h["title"] for h in hits]
    ex = _http_get_json(base, {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                               "titles": titles[0], "format": "json", "redirects": 1})
    pages = ex.get("query", {}).get("pages", {})
    extract = next(iter(pages.values()), {}).get("extract", "") if pages else ""
    return json.dumps({
        "top_title": titles[0],
        "url": f"https://{lang}.wikipedia.org/wiki/{titles[0].replace(' ', '_')}",
        "summary": extract[:2500],
        "other_titles": titles[1:],
    }, ensure_ascii=False)


WIKIPEDIA = Tool(
    name="wikipedia_search",
    description=(
        "Търси в Wikipedia и връща резюмето на най-добрата статия плюс заглавия на още 2 статии. "
        "Ползвай за енциклопедични факти (хора, места, история, наука). Не е подходящ за новини от последните дни."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Ключови думи за търсене."},
            "lang": {"type": "string", "enum": ["bg", "en"], "description": "Език на Wikipedia. За световни теми 'en' има повече."},
        },
        "required": ["query", "lang"],
        "additionalProperties": False,
    },
    func=wikipedia_search,
)


# ---------------------------------------------------------------------------
# 4) Текуща дата и час. LLM-ът НЕ знае коя дата е днес – това е класически
#    пример защо агентът има нужда от инструменти.
# ---------------------------------------------------------------------------
_WEEKDAYS_BG = ["понеделник", "вторник", "сряда", "четвъртък", "петък", "събота", "неделя"]


def get_current_datetime(timezone: str) -> str:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        raise ToolError(f"Непозната часова зона '{timezone}'. Пример: 'Europe/Sofia'.")
    return json.dumps({"iso": now.isoformat(timespec="seconds"), "weekday": _WEEKDAYS_BG[now.weekday()],
                       "timezone": timezone}, ensure_ascii=False)


DATETIME = Tool(
    name="get_current_datetime",
    description="Връща текущата дата, час и ден от седмицата в дадена часова зона. Ползвай, когато отговорът зависи от 'днес', 'утре', 'сега'.",
    input_schema={
        "type": "object",
        "properties": {"timezone": {"type": "string", "description": "IANA часова зона, напр. 'Europe/Sofia'."}},
        "required": ["timezone"],
        "additionalProperties": False,
    },
    func=get_current_datetime,
    timeout_s=5,
)


# ---------------------------------------------------------------------------
# 5) Търсене в записките от курса (мини-RAG, BM25 по секции на .md файлове).
#    Връзка с rag_chatbot проекта: там е пълният pipeline с embeddings + FAISS;
#    тук е олекотен, за да няма тежки зависимости. Агентът сам решава КОГА да търси.
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


@dataclass
class NotesIndex:
    chunks: list[dict] = field(default_factory=list)  # {"source", "section", "text", "tokens"}
    df: dict[str, int] = field(default_factory=dict)
    avgdl: float = 0.0

    @classmethod
    def from_dir(cls, folder: str | Path) -> "NotesIndex":
        idx = cls()
        for path in sorted(Path(folder).glob("*.md")):
            title, section, buf = path.stem, "", []
            for line in path.read_text(encoding="utf-8").splitlines() + ["## END"]:
                if line.startswith("#"):
                    if buf and "".join(buf).strip():
                        text = "\n".join(buf).strip()
                        idx.chunks.append({"source": path.name, "section": section or title, "text": text,
                                           "tokens": _tokens(section + " " + text)})
                    section, buf = line.lstrip("# ").strip(), []
                else:
                    buf.append(line)
        for c in idx.chunks:
            for t in set(c["tokens"]):
                idx.df[t] = idx.df.get(t, 0) + 1
        idx.avgdl = sum(len(c["tokens"]) for c in idx.chunks) / max(1, len(idx.chunks))
        return idx

    def search(self, query: str, k: int = 3, k1: float = 1.5, b: float = 0.75) -> list[dict]:
        n, q = len(self.chunks), _tokens(query)
        scored = []
        for c in self.chunks:
            tf, dl, s = {}, len(c["tokens"]), 0.0
            for t in c["tokens"]:
                tf[t] = tf.get(t, 0) + 1
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avgdl))
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [{"source": c["source"], "section": c["section"], "score": round(s, 2), "text": c["text"][:1200]}
                for s, c in scored[:k]]


def make_course_notes_tool(folder: str | Path) -> Tool:
    index = NotesIndex.from_dir(folder)
    if not index.chunks:
        raise FileNotFoundError(f"Няма .md файлове в {folder}")

    def search_course_notes(query: str) -> str:
        hits = index.search(query)
        if not hits:
            return json.dumps({"results": [], "note": "Нищо релевантно в записките."}, ensure_ascii=False)
        return json.dumps({"results": hits}, ensure_ascii=False)

    return Tool(
        name="search_course_notes",
        description=(
            "Търси в личните записки на потребителя от курса по Deep Learning (Keras, CNN, RNN/LSTM, трансформъри, "
            "регуляризация, автоенкодери). Връща до 3 откъса с източник. Ползвай го ПРЕДИ общите си знания, когато "
            "въпросът е за материала от курса, и цитирай източника."
        ),
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Въпрос или ключови думи, на български или английски."}},
            "required": ["query"],
            "additionalProperties": False,
        },
        func=search_course_notes,
        timeout_s=5,
    )


# ---------------------------------------------------------------------------
# 6) Дългосрочна памет: бележки във файл. Записът е СТРАНИЧЕН ЕФЕКТ, затова
#    изисква одобрение от човек (human-in-the-loop). Четенето – не.
# ---------------------------------------------------------------------------
def make_memory_tools(path: str | Path = "agent_notes.json") -> list[Tool]:
    path = Path(path)

    def _load() -> list[dict]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def save_note(note: str) -> str:
        if len(note) > 500:
            raise ToolError("Бележката е твърде дълга (макс. 500 знака).")
        notes = _load()
        notes.append({"note": note, "saved_at": datetime.now().isoformat(timespec="seconds")})
        path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
        return json.dumps({"saved": True, "total_notes": len(notes)})

    def read_notes() -> str:
        return json.dumps({"notes": _load()[-20:]}, ensure_ascii=False)

    return [
        Tool(
            name="save_note",
            description="Запазва кратка бележка за потребителя за бъдещи разговори (предпочитания, факти, които е споделил). "
                        "Ползвай само когато потребителят изрично поиска да запомниш нещо.",
            input_schema={"type": "object", "properties": {"note": {"type": "string"}},
                          "required": ["note"], "additionalProperties": False},
            func=save_note, requires_approval=True, timeout_s=5,
        ),
        Tool(
            name="read_notes",
            description="Чете запазените бележки за потребителя от минали разговори. Ползвай, когато въпросът може да зависи от тях "
                        "(напр. 'какво ти казах, че...', 'в моя град').",
            input_schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            func=read_notes, timeout_s=5,
        ),
    ]


# Сървърен инструмент: изпълнява се на сървърите на Anthropic, не при нас.
# Няма функция за изпълнение – резултатът идва директно в отговора на модела.
# Струва допълнително на търсене (виж cost.py).
WEB_SEARCH_SERVER_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 3}


def default_tools(notes_dir: str | Path | None = None, memory_path: str | Path | None = "agent_notes.json") -> list[Tool]:
    tools = [CALCULATOR, WEATHER, WIKIPEDIA, DATETIME]
    if notes_dir and Path(notes_dir).exists():
        tools.append(make_course_notes_tool(notes_dir))
    if memory_path:
        tools.extend(make_memory_tools(memory_path))
    return tools
