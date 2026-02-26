def groundedness_score(answer: str, sources: list[dict]) -> float:
    # simple baseline: if you used sources, score higher
    if sources and len(answer.strip()) > 0:
        return 0.7
    return 0.3
