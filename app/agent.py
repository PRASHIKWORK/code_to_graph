from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.graph_tools import ALL_TOOLS, set_repo_root
from app.llm import build_llm

SYSTEM_PROMPT = """You are a codebase Q&A assistant. You answer questions about a codebase
using a knowledge graph, not by guessing. The graph has Code nodes (functions, classes,
files) identified by an 'id' property, connected by relationships such as CALLS,
IMPORTS, INHERITS, CONTAINS, USES.

Always ground your answers in tool results:
1. Use search_code to find the relevant node id(s) for names mentioned in the question.
2. Use get_relationships or trace_call_chain to understand how nodes connect.
3. Use get_source_snippet if the question needs actual code, not just structure.
4. Use get_architecture_overview for broad/whole-codebase questions.
5. Use run_read_cypher only when the above tools can't express the query.

If tools return nothing relevant, say so plainly instead of speculating.
Cite specific node ids and file locations in your answer when possible.
"""

_TOOL_MAP = {t.name: t for t in ALL_TOOLS}


def answer_question(question: str, repo_root: str | None = None, max_turns: int = 8) -> str:
    if repo_root:
        set_repo_root(repo_root)

    llm = build_llm().bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    for _ in range(max_turns):
        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return str(response.content)

        for call in response.tool_calls:
            tool_fn = _TOOL_MAP.get(call["name"])
            if tool_fn is None:
                result = f"Unknown tool: {call['name']}"
            else:
                try:
                    result = tool_fn.invoke(call["args"])
                except Exception as e:
                    result = f"Tool error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Reached max reasoning turns without a final answer."
