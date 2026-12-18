# 🤖 AI агент с tool use (Claude API)

LLM агент, който **сам решава** кога да извика инструмент: калкулатор, прогноза за времето, Wikipedia, текуща дата, търсене в записки от курса (agentic RAG) и дългосрочна памет. Agent loop-ът е написан **на ръка** върху Claude Messages API, с guardrails, trace, следене на цената, eval набор и Gradio UI.

**Стек:** Python · Anthropic SDK (`claude-opus-5-5`) · Open-Meteo · Wikipedia API · Gradio · pandas · pytest · MCP

```
👤 Къде ще е по-топло утре – във Варна или в София?
🧠 стъпка 1: stop_reason=tool_use
   🔧 get_weather({"city": "Варна", "days": 2})      ← два паралелни извиквания
   🔧 get_weather({"city": "София", "days": 2})
   ✅ get_weather → {"place": "Варна, България", "daily": [...]}
   ✅ get_weather → {"place": "София, България", "daily": [...]}
🧠 стъпка 2: stop_reason=end_turn
🏁 край – 2 LLM извиквания | ~$0.02
```

## Структура

```
ai_agent/
├── ai_agent.ipynb          # Colab тетрадка с обяснения (генерира се от build_notebook.py)
├── agent/
│   ├── tools.py            # инструменти: дефиниция (JSON Schema) + безопасно изпълнение
│   ├── loop.py             # Agent: цикъл, guardrails, памет, одобрения
│   ├── tracing.py          # trace на стъпките, токени, цена в $
│   └── evals.py            # 13 eval случая + runner
├── app.py                  # CLI и Gradio UI
├── examples/
│   ├── tool_runner_version.py   # същото с SDK Tool Runner (без ръчен цикъл)
│   └── mcp_server.py            # инструментите като MCP сървър
├── data/course_notes/      # записки (същите като в rag_chatbot)
├── tests/                  # 33 теста с фалшив API, без ключ
└── .github/workflows/ci.yml
```

## Пускане

**Colab:** качи `ai_agent.ipynb`, добави `ANTHROPIC_API_KEY` в 🔑 Secrets и пусни всичко. Тетрадката сама записва модулите.

**Локално:**
```bash
pip install -r requirements.txt
ant auth login              # вход през браузъра; или: export ANTHROPIC_API_KEY=...
python app.py               # CLI чат (/reset, /cost, /save, /exit)
python app.py --ui          # Gradio на http://127.0.0.1:7860
python app.py --notes data/course_notes --web-search   # + записки + сървърно уеб търсене
python -m pytest -q         # тестове, без ключ
```

## Как работи

1. **Инструмент** = `name` + `description` + `input_schema` (JSON Schema, `strict: true`). Моделът вижда само тях, не кода.
2. **Цикъл:** пращаме историята и инструментите → ако `stop_reason == "tool_use"`, изпълняваме всички поискани инструменти (паралелно), връщаме резултатите като `tool_result` в **едно** user съобщение и повтаряме → при `end_turn` връщаме текста.
3. **Грешки** в инструмент → `tool_result` с `is_error: true`; моделът сам поправя входа или обяснява.
4. **Памет:** `agent.messages` (история на разговора) + `save_note`/`read_notes` (JSON файл между разговорите).

### Guardrails
| Риск | Защита |
|---|---|
| безкраен цикъл / разходи | `max_steps` (последната стъпка е с `tool_choice: none`, за да отговори с наличното) и `max_cost_usd` на въпрос |
| изпълнение на код от модела | калкулатор чрез AST whitelist, без `eval`; лимит на степента |
| грешен вход | `strict` схеми + валидиране в кода (вкл. диапазони, които strict не поддържа) |
| зависнал външен API | timeout за всеки инструмент; грешката става `is_error` |
| огромен резултат | съкращаване до `max_result_chars` |
| SSRF / изтичане на данни | allowlist на хостове за HTTP инструментите |
| странични ефекти | `requires_approval` → човек одобрява; **по подразбиране отказ** |
| prompt injection в резултатите | system prompt: резултатите са данни; плюс одобрение и минимални права |
| отказ на модела | `fallbacks="default"` (резервен модел) + обработка на `refusal` |
| отрязан отговор | `max_tokens` → инструментите **не** се изпълняват, историята се „затваря" валидно |

### Цена
Броим `input`, `output`, кеш запис и кеш четене от `response.usage` по цените на Opus 5.5 ($4 / $20 за 1M токена). `cache_control` кешира повтарящия се префикс (инструменти + system + история), който в цикъла се праща на всяка стъпка.

## Evals
`agent/evals.py`: 13 случая (калкулатор, дата, време, Wikipedia, комбинирани, записки, и случаи **без** инструмент). Проверява траекторията (нужни/забранени инструменти), факта в отговора (regex) и стъпки/токени/$/секунди. `skip_network=True` пропуска случаите с външни API.

## Какво е тествано и какво не
- ✅ 33 pytest теста с истинското `anthropic` SDK и фалшив HTTP транспорт: формат на заявките, thinking блокове, паралелни резултати, грешки, guardrails, одобрения, памет, eval runner, инструментите с mock HTTP.
- ✅ Цялата тетрадка, пусната срещу локален фалшив API сървър; Gradio UI-ят, извикан през `gradio_client`; Tool Runner примерът и MCP сървърът (`list_tools`/`call_tool`).
- ❌ **Не е тествано с истинския Claude API** (няма ключ в средата) и с истинските Open-Meteo / Wikipedia (блокирани там). Реалното поведение на модела, успеваемостта на eval-а и реалните цени ще се видят при първото пускане.

## Идеи за v2
LLM-as-judge · streaming в UI · FAISS + e5 индексът от `rag_chatbot` като инструмент · инструмент към `model_api` (болести по растения по снимка) · multi-agent (оркестратор + специалисти) · деплой в HF Spaces.
