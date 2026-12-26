"""Text perturbations that imitate how people dodge keyword filters."""
import random
import re

LEET = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"})
WORD = re.compile(r"[A-Za-z]{4,}")
SKIP = {"USER", "URL"}


def _swap(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


def _dots(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word))
    return word[:i] + "." + word[i:]


def _repeat(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word))
    return word[:i] + word[i] * 2 + word[i:]


ATTACKS = {
    "leetspeak": lambda w, rng: w.lower().translate(LEET),
    "swapped letters": _swap,
    "inserted dot": _dots,
    "repeated letters": _repeat,
}


def attack(text: str, name: str, rate: float = 0.5, seed: int = 0) -> str:
    """Perturb about `rate` of the words with four or more letters."""
    rng = random.Random(f"{seed}|{name}|{text}")

    def edit(match: re.Match) -> str:
        word = match.group()
        if word in SKIP or rng.random() > rate:
            return word
        return ATTACKS[name](word, rng)

    return WORD.sub(edit, text)
