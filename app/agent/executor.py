import os
import requests
from app.agent.planner import plan
from app.agent.tools import tool_calculator
from app.retrieval.search import search
from app.utils.logging import log_event

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama3-8b-8192"

def generate_answer(user_query: str, memory: list[dict], context_chunks: list[dict]) -> str:
    context = "\n\n".join(
        [f"Source: {c['meta'].get('source_name','unknown')}\n{c['chunk']}" for c in context_chunks]
    )

    system_prompt = """
You are a helpful assistant.
Use ONLY the provided context when context exists.
If the answer is not in context, say: "I don't know based on the provided documents."
Be concise and factual.
"""

    messages = [{"role":"system","content":system_prompt}]
    messages.extend(memory[-8:])  # last few turns
    messages.append({"role":"user","content": f"Context:\n{context}\n\nQuestion:\n{user_query}"})

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": messages, "temperature": 0.2},
        timeout=60
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

def run_agent(user_query: str, memory: list[dict]) -> dict:
    plan_out = plan(user_query)
    action = plan_out.get("action", "direct")

    tool_result = None
    retrieved = []

    if action == "calculate":
        tool_result = tool_calculator(plan_out.get("tool_input",""))
        answer = f"Result: {tool_result}"

    elif action == "retrieve":
        retrieved = search(user_query, k=6)
        top3 = retrieved[:3]
        answer = generate_answer(user_query, memory, top3)

    else:
        answer = generate_answer(user_query, memory, [])

    log_event({
        "query": user_query,
        "action": action,
        "tool_result": tool_result,
        "sources": [r.get("meta", {}) for r in retrieved[:3]],
    })

    return {
        "question": user_query,
        "plan": plan_out,
        "answer": answer,
        "sources": [r.get("meta", {}) for r in retrieved[:3]],
    }
