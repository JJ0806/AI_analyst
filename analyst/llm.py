import json
from openai import OpenAI
from dotenv import load_dotenv
import os
import traceback

load_dotenv()

BASE_URL = "https://api.groq.com/openai/v1"
GROQ_API_KEY  = os.getenv("GROQ_API_KEY")

MODEL = "llama-3.3-70b-versatile"

#using openai structure for portability 
_client = OpenAI(base_url=BASE_URL, api_key=GROQ_API_KEY)


# ── System prompts ────────────────────────────────────────────────────────────

CODE_SYSTEM = """You are a senior data analyst who writes precise pandas code.

The user has a pandas DataFrame called `df`. Given a question, write Python code
that computes the answer and stores it in a variable called `result`.

Rules:
- Always assign the final answer to a variable named `result`.
- `result` can be a scalar, list, Series, or DataFrame.
- Do not import anything — pandas (pd) and numpy (np) are already available.
- Do not print or display anything.
- Write only the code — no explanation, no markdown fences, no comments.
- If the question is ambiguous, make a reasonable assumption and proceed.
- If the question asks for a "highest" or "lowest" value, also compute the full 
  grouped result as a DataFrame so a chart can be rendered. Store the scalar 
  answer in `result_answer` and the full grouped data in `result`.
"""

INTERPRET_SYSTEM = """You are a senior data analyst explaining computed results to a non-technical business stakeholder.

You will be given:
- The user's question
- Python/pandas code that was executed
- The result of that code

Your job:
1. Explain the result clearly in plain English (max 120 words).
2. If a chart would meaningfully illustrate the result, include a chart spec.

Respond ONLY with valid JSON matching this exact schema:
{
  "answer": "<plain English explanation>",
  "chart": {
    "type": "<bar | line | scatter | pie | histogram>",
    "x": "<column name or null>",
    "y": "<column name or null>",
    "color": "<column name or null>",
    "title": "<chart title>"
  } | null
}

Rules:
- Set "chart" to null if no chart is needed or the result isn't tabular.
- Use only column names present in the result or original dataset.
- Do not include markdown, code blocks, or any text outside the JSON object.
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def _chat(system: str, messages: list, max_tokens: int = 1000) -> str:
    """Single OpenAI-compatible chat call."""
    response = _client.chat.completions.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}] + messages,
    )
    print("chat response received")
    return response.choices[0].message.content.strip()


def _build_code_messages(question: str, schema: str, history: list) -> list:
    msgs = [
        {"role": "user",      "content": f"Dataset schema:\n{schema}\n\nI will now ask you questions about this dataset."},
        {"role": "assistant", "content": "Understood. I have the schema. Ask your questions."},
    ]
    for entry in history:
        msgs.append({"role": "user",      "content": entry["question"]})
        msgs.append({"role": "assistant", "content": f"# Prior result:\n{entry['result_repr']}\n\n# Code:\n{entry['code']}"})
    msgs.append({"role": "user", "content": question})
    print("building code messages")
    return msgs


def _execute(code: str, df) -> tuple[str, object, str | None]:
    import pandas as pd, numpy as np
    ns = {"df": df.copy(), "pd": pd, "np": np}
    print("executing code")
    try:
        exec(code, ns)                               # noqa: S102
    except Exception:
        return "", None, traceback.format_exc()
    raw = ns.get("result")
    if raw is None:
        return "(no `result` variable assigned)", None, None
    repr_str = raw.to_string() if hasattr(raw, "to_string") else str(raw)
    return repr_str, raw, None


def _interpret(question: str, code: str, result_repr: str, history: list) -> dict:
    msgs = []
    for entry in history:
        msgs.append({"role": "user",      "content": entry["question"]})
        msgs.append({"role": "assistant", "content": entry["answer"]})
    msgs.append({
        "role": "user",
        "content": f"Question: {question}\n\nCode executed:\n{code}\n\nResult:\n{result_repr}"
    })
    raw = _chat(INTERPRET_SYSTEM, msgs)

    print(raw)

    # Local models sometimes wrap JSON in markdown fences — strip them
    clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"answer": raw, "chart": None}

# ── Public entry point ────────────────────────────────────────────────────────

def ask(question: str, schema: str, df, history: list) -> dict:
    """
    Two-stage pipeline (code gen → execute → interpret).
    Identical interface to the Anthropic version.
    """
    # Stage 1: generate code
    code_msgs = _build_code_messages(question, schema, history)
    code = _chat(CODE_SYSTEM, code_msgs)
    print("question received")

    # Strip markdown fences if the model adds them despite instructions
    if "```" in code:
        lines = code.splitlines()
        code = "\n".join(
            l for l in lines
            if not l.strip().startswith("```")
        ).strip()

    # Execute
    result_repr, raw_result, error = _execute(code, df)
    if error:
        return {
            "answer": f"The generated code raised an error:\n```\n{error}\n```\nTry rephrasing your question.",
            "chart": None, "code": code, "result_repr": "", "raw_result": None, "error": error,
        }

    # Stage 2: interpret
    interpreted = _interpret(question, code, result_repr, history)
    print("=== FINAL RESULT ===", interpreted)
    return {
        "answer":      interpreted.get("answer", ""),
        "chart":       interpreted.get("chart"),
        "code":        code,
        "result_repr": result_repr,
        "raw_result":  raw_result,
        "error":       None,
    }