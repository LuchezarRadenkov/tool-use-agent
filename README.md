# AI Agent with Tool Use (hand-written loop on the Claude API)

[![CI](https://github.com/LuchezarRadenkov/tool-use-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/LuchezarRadenkov/tool-use-agent/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuchezarRadenkov/tool-use-agent/blob/main/ai_agent.ipynb)

An LLM agent that **decides on its own** when to call tools: a safe calculator, weather forecast, Wikipedia, current date, search over my course notes (agentic RAG) and long-term memory. The agent loop is written **by hand** on the Claude Messages API, with guardrails, tracing, cost tracking, an eval set and a Gradio UI. The same agent is also shown with the SDK's Tool Runner and exposed as an MCP server.

**Stack:** Python · Anthropic SDK (`claude-opus-5-5`) · Open-Meteo · Wikipedia API · Gradio · MCP · pytest

```
👤 Where will it be warmer tomorrow, Varna or Sofia?
🧠 step 1: stop_reason=tool_use
   🔧 get_weather({"city": "Varna", "days": 2})      ← two parallel calls
   🔧 get_weather({"city": "Sofia", "days": 2})
🧠 step 2: stop_reason=end_turn
🏁 done – 2 LLM calls | ~$0.02
```

## How it works

1. A **tool** is `name` + `description` + `input_schema` (strict JSON Schema). The model sees only these, never the code.
2. **Loop:** send history + tools → if `stop_reason == "tool_use"`, run all requested tools (in parallel), return every `tool_result` in one user message, repeat → on `end_turn` return the text.
3. Tool **errors** become `tool_result` with `is_error: true`, so the model can fix its input.
4. **Memory:** conversation history plus `save_note` / `read_notes` persisted between sessions.

## Guardrails

| Risk | Mitigation |
|---|---|
| infinite loop / runaway cost | `max_steps` (last step forces `tool_choice: none`) and `max_cost_usd` per question |
| code execution | calculator via AST whitelist, no `eval` |
| bad input | strict schemas + range validation in code |
| hanging external API | per-tool timeout, error returned as `is_error` |
| huge tool output | truncated to `max_result_chars` |
| SSRF / data exfiltration | host allowlist for HTTP tools |
| side effects | `requires_approval` → human approves, **deny by default** |
| prompt injection in results | system prompt treats tool output as data; approvals and least privilege |
| truncated response | on `max_tokens` tools are **not** executed and history is closed validly |

Cost is computed from `response.usage` (input, output, cache write/read); prompt caching covers the repeated prefix (tools + system + history).

## Project layout

```
agent/        tools.py · loop.py · tracing.py · evals.py
app.py        CLI and Gradio UI
examples/     tool_runner_version.py · mcp_server.py
data/         course notes for the search tool
tests/        33 tests with a fake HTTP transport (no API key needed)
```

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python app.py            # CLI chat
python app.py --ui       # Gradio at http://127.0.0.1:7860
python -m pytest -q      # offline tests
```

## Evals

13 cases (single tool, multi-tool, notes search, and questions that need **no** tool). Each case checks the trajectory (required / forbidden tools), the fact in the answer (regex), and steps, tokens, $ and seconds.

> Eval pass rate and real costs: fill in after the first run with an API key.

## Notes

The notebook's explanations are in Bulgarian; code and this README are in English. Original notes: [docs/README.bg.md](docs/README.bg.md).

## Next steps

LLM-as-judge for evals, streaming UI, FAISS index from the RAG project as a tool, a tool that calls the plant-disease API, multi-agent orchestration.
