from .metrics import basic_metrics
from .groundedness import groundedness_score

def evaluate(answer: str, sources: list[dict]) -> dict:
    m = basic_metrics(answer)
    m["groundedness"] = groundedness_score(answer, sources)
    return m
