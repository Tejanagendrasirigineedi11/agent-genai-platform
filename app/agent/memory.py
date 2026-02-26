from pathlib import Path
import json

MEM_PATH = Path("data/memory.json")
MEM_PATH.parent.mkdir(parents=True, exist_ok=True)

def load_memory() -> list[dict]:
    if MEM_PATH.exists():
        return json.loads(MEM_PATH.read_text(encoding="utf-8"))
    return []

def save_memory(mem: list[dict]):
    MEM_PATH.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")

def add_turn(mem: list[dict], role: str, content: str, max_turns: int = 12) -> list[dict]:
    mem.append({"role": role, "content": content})
    if len(mem) > max_turns:
        mem = mem[-max_turns:]
    save_memory(mem)
    return mem
