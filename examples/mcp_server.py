"""Нашите инструменти като MCP сървър (Model Context Protocol).

MCP е отворен стандарт: веднъж напишеш инструментите като MCP сървър и всеки
MCP клиент може да ги ползва – Claude Desktop, Claude Code, IDE-та, други агенти.
Това е "USB-C за инструменти на LLM".

    pip install "mcp>=2"
    python examples/mcp_server.py            # stdio транспорт (за Claude Desktop / Claude Code)

Добавяне в Claude Code:  claude mcp add my-tools -- python /път/до/examples/mcp_server.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # mcp 2.x (в 1.x беше FastMCP)

from agent import tools as T

NOTES_DIR = Path(__file__).resolve().parents[1] / "data" / "course_notes"
_notes = T.make_course_notes_tool(NOTES_DIR) if NOTES_DIR.exists() else None

mcp = MCPServer("learning-agent-tools", instructions="Калкулатор, време, Wikipedia и записки от курса по DL.")


@mcp.tool(description=T.CALCULATOR.description)
def calculator(expression: str) -> str:
    return T.calculator(expression)  # ToolError -> MCP го връща като грешка на инструмента


@mcp.tool(description=T.WEATHER.description)
def get_weather(city: str, days: int = 2) -> str:
    return T.get_weather(city, days)


@mcp.tool(description=T.WIKIPEDIA.description)
def wikipedia_search(query: str, lang: str = "bg") -> str:
    return T.wikipedia_search(query, lang)


if _notes:
    @mcp.tool(description=_notes.description)
    def search_course_notes(query: str) -> str:
        return _notes.func(query)


if __name__ == "__main__":
    mcp.run()  # stdio
