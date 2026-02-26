import os
import requests
import json

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama3-8b-8192"

def plan(user_query: str) -> dict:
    system_prompt = """
You are a planner for an AI agent.

Choose one action:
- "retrieve" (needs knowledge from indexed docs/urls)
- "calculate" (math expression)
- "direct" (no tools needed)

Return ONLY valid JSON:
{"action":"...", "tool_input":"...", "reason":"..."}
"""
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "messages": [
                {"role":"system","content": system_prompt},
                {"role":"user","content": user_query}
            ],
            "temperature": 0
        },
        timeout=30
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]

    # robust JSON parse
    try:
        return json.loads(content)
    except Exception:
        # fallback if model adds text
        start = content.find("{")
        end = content.rfind("}")
        return json.loads(content[start:end+1])
