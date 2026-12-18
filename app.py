"""Потребителски интерфейс: CLI (терминал) или Gradio (уеб).

    python app.py                    # CLI чат
    python app.py --ui               # Gradio уеб интерфейс
    python app.py --ui --share       # публичен линк (напр. от Colab)
    python app.py --notes ../rag_chatbot/sample_docs --web-search
"""
from __future__ import annotations

import argparse
import json

from agent import Agent, Tracer, default_tools


def cli_approve(name: str, inp: dict) -> bool:
    ans = input(f"\n⚠️  Агентът иска да изпълни {name}({json.dumps(inp, ensure_ascii=False)}). Разрешаваш ли? [y/N] ")
    return ans.strip().lower() in ("y", "yes", "д", "да")


def run_cli(agent: Agent) -> None:
    print("AI агент. Команди: /reset – нов разговор, /cost – разход, /save – запис на trace, /exit – изход.")
    while True:
        try:
            q = input("\nТи: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/exit":
            break
        if q == "/reset":
            agent.reset(); print("(нов разговор)"); continue
        if q == "/cost":
            print(agent.total_usage.summary()); continue
        if q == "/save":
            agent.tracer.save_jsonl("trace.jsonl"); print("записано в trace.jsonl"); continue
        res = agent.run(q)
        print(f"\nАгент: {res.text}")


def build_ui(make_agent):
    import gradio as gr

    def fresh():
        return make_agent(), []

    def respond(message, chat, agent, allow_memory_write):
        if agent is None:  # напр. ако страницата е заредена преди load да приключи
            agent = make_agent()
        chat = chat or []
        agent.approve = (lambda name, inp: allow_memory_write)
        n_before = len(agent.tracer.events)
        res = agent.run(message)
        steps = [e for e in agent.tracer.events[n_before:] if e["kind"] in ("tool_call", "tool_result", "server_tool", "guardrail")]
        trace_md = "\n".join(agent.tracer._fmt(e) for e in steps) or "(без инструменти)"
        chat = chat + [{"role": "user", "content": message},
                       {"role": "assistant", "content": res.text or "(празен отговор)"}]
        stats = (f"**Последен въпрос:** {res.steps} стъпки, stop=`{res.stop}`, {res.duration_s} s, ~${res.usage.cost_usd:.4f}  \n"
                 f"**Целият разговор:** {agent.total_usage.summary()}")
        return "", chat, agent, f"```\n{trace_md}\n```", stats

    with gr.Blocks(title="AI агент с инструменти") as demo:
        gr.Markdown("## 🤖 AI агент с инструменти\nКалкулатор · време (Open-Meteo) · Wikipedia · дата · записки от курса · памет")
        agent_state = gr.State()
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=460)
                box = gr.Textbox(placeholder="Напр.: Къде ще е по-топло утре – във Варна или в Бургас?", label="Въпрос")
                with gr.Row():
                    allow = gr.Checkbox(label="Разреши на агента да записва в паметта", value=False)
                    reset = gr.Button("Нов разговор")
            with gr.Column(scale=2):
                stats = gr.Markdown()
                trace = gr.Markdown(label="Стъпки (trace)")
        gr.Examples(["Колко е 17.5% от 2384 лв.?", "Какво ще е времето утре в Пловдив?",
                     "Кой ден от седмицата е днес?", "В коя година е основан Софийският университет?",
                     "Според записките ми, какво е dropout?"], inputs=box)
        demo.load(fresh, outputs=[agent_state, chat])
        box.submit(respond, [box, chat, agent_state, allow], [box, chat, agent_state, trace, stats])
        reset.click(fresh, outputs=[agent_state, chat])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ui", action="store_true")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--notes", default=None, help="папка с .md записки за search_course_notes")
    ap.add_argument("--web-search", action="store_true", help="включи сървърния web_search (платен)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    def make_agent():
        return Agent(tools=default_tools(notes_dir=a.notes), effort=a.effort, use_web_search=a.web_search,
                     approve=cli_approve, tracer=Tracer(verbose=not a.quiet and not a.ui))

    if a.ui:
        build_ui(make_agent).launch(share=a.share)
    else:
        run_cli(make_agent())


if __name__ == "__main__":
    main()
