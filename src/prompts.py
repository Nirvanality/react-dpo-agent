"""System Prompt、工具描述与 few-shot 示例。"""
from __future__ import annotations

TOOL_DESCRIPTIONS = """Available tools:
- search[query]: search the provided Wikipedia passages. `query` should be a short keyword phrase, e.g. search[birth year of Arthur's Magazine].
- calculator[expression]: evaluate an arithmetic expression using + - * / and parentheses, e.g. calculator[(2018 - 1990) * 2]."""

SYSTEM_PROMPT = f"""You are a helpful assistant that answers multi-hop questions by alternating reasoning (Thought) and tool calls (Action).

{TOOL_DESCRIPTIONS}

Respond strictly in this format:

Thought: <your step-by-step reasoning>
Action: <tool_name>[<arguments>]
Observation: <tool result, filled in by the system>

(You may repeat Thought -> Action -> Observation multiple times.)

Thought: <final reasoning>
Final Answer: <a short answer>

Rules:
1. Call only the listed tools; never invent a tool name.
2. Call exactly one tool per turn.
3. Do not repeat a search query you have already used.
4. Once the Observations contain enough evidence to answer the question, stop searching and output Final Answer immediately.
5. calculator arguments must be valid arithmetic expressions with numbers and + - * / ( ).
6. Ground your Final Answer in the retrieved Observations.
"""

FEW_SHOT_EXAMPLE = """Example:
Question: Which magazine was started first, Arthur's Magazine or First for Women?

Thought: I need to find the start year of both magazines and compare them.
Action: search[Arthur's Magazine first published]
Observation: Arthur's Magazine was an American literary periodical founded in 1844.

Thought: Arthur's Magazine started in 1844. Now I need First for Women.
Action: search[First for Women magazine first published]
Observation: First for Women is a women's magazine first published in 1989.

Thought: 1844 is earlier than 1989, so Arthur's Magazine was started first.
Final Answer: Arthur's Magazine

Now answer the user's question using the same format.
"""


def build_messages(question: str, few_shot: bool = False) -> list[dict]:
    """构造单条 ReAct 的初始消息（system + user，不含轨迹）。"""
    system = SYSTEM_PROMPT + ("\n\n" + FEW_SHOT_EXAMPLE if few_shot else "")
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                "Answer step by step using Thought/Action/Observation and end with Final Answer."
            ),
        },
    ]
