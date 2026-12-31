"""Overlapping full-resolution tiles for the forgery detector: every box up to TILE - STRIDE pixels wide lies whole
inside at least one tile. The page score is the highest P(yes) over its tiles."""

TILE, STRIDE = 768, 512
PROMPT = (
    "You are a forensic document examiner. This is a crop of a scanned document at full resolution. "
    "Has any text in it been digitally altered by an image editor? Answer yes or no."
)


def starts(length: int) -> list[int]:
    if length <= TILE:
        return [0]
    out = list(range(0, length - TILE, STRIDE))
    return [*out, length - TILE]


def tile_boxes(w: int, h: int) -> list[tuple[int, int, int, int]]:
    return [(x, y, min(x + TILE, w), min(y + TILE, h)) for y in starts(h) for x in starts(w)]


def yes_probability(top: dict[str, float]) -> float:
    """P(yes) renormalised over yes and no, from the first answer token's top log-probabilities (token to probability).
    Tokens that differ only in case or spacing are pooled."""
    probs: dict[str, float] = {}
    for token, p in top.items():
        w = token.strip().lower()
        probs[w] = probs.get(w, 0.0) + p
    yes, no = probs.get("yes", 0.0), probs.get("no", 0.0)
    return yes / (yes + no) if yes + no else 0.5
