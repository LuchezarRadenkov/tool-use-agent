# tool-use-agent

Small agent on the Claude API that can call tools (calculator, weather, Wikipedia, date, search over my course notes, notes memory). I wrote the agent loop myself instead of using a framework, to see how tool calling actually works.

Has step and cost limits, approval for tools with side effects, a simple trace with token cost, and a few eval cases.

## Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python app.py          # cli
python app.py --ui     # gradio
pytest                 # tests use a fake API, no key needed
```

There's also a Colab notebook (`ai_agent.ipynb`) with the same code step by step.

`examples/` has the same agent with the SDK tool runner and as an MCP server.
