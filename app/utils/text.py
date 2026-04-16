import re


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    collapsed = re.sub(r"\s+", " ", lowered)
    return collapsed


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    return [token for token in re.split(r"[^a-z0-9_]+", normalized) if token]


def token_set(text: str) -> set[str]:
    return set(tokenize(text))
