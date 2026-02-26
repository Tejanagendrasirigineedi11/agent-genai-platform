def basic_metrics(answer: str) -> dict:
    return {
        "answer_length": len(answer),
        "has_i_dont_know": "I don't know" in answer
    }
