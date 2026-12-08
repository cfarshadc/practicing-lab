import random
import re

Training_Data = [
    "The cat sleeps on the warm mat.",
    "The dog chases a red ball in the yard.",
    "The cat chases a toy mouse in the room.",
    "A dog sleeps near the warm fireplace.",
    "The little cat watches birds outside the window.",
]

START = "<START>"
END = "<END>"


def tokenize(sentence: str) -> list[str]:
    return re.findall(r"\w+|[.!?]", sentence.lower())


def build_transition_counts(sentences: list[str]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for sent in sentences:
        tokens = [START] + tokenize(sent) + [END]
        for prev_tok, next_tok in zip(tokens, tokens[1:]):
            counts.setdefault(prev_tok, {})
            counts[prev_tok][next_tok] = counts[prev_tok].get(next_tok, 0) + 1
    return counts


def sample_next_token(next_counts: dict[str, int], temperature: float = 1.0) -> str:
    tokens = list(next_counts.keys())
    # Apply temperature to raw counts as a simple randomness dial
    weights = [c ** (1.0 / max(temperature, 1e-6)) for c in next_counts.values()]
    return random.choices(tokens, weights=weights, k=1)[0]


def generate_sentence(
    counts: dict[str, dict[str, int]],
    start_word: str | None = None,
    max_tokens: int = 15,
    temperature: float = 1.0,
) -> str:
    current = start_word.lower() if start_word and start_word.lower() in counts else START
    out: list[str] = [] if current == START else [current]

    for _ in range(max_tokens):
        if current not in counts:
            break
        nxt = sample_next_token(counts[current], temperature=temperature)
        if nxt == END:
            break
        out.append(nxt)
        current = nxt

    text = " ".join(out)
    # Attach punctuation cleanly
    return re.sub(r"\s+([.!?])", r"\1", text).capitalize()


model = build_transition_counts(Training_Data)
for _ in range(5):
    print(generate_sentence(model, temperature=1))
