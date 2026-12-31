"""Overlapping full-resolution tiles: every box up to TILE - STRIDE pixels wide lies whole inside at least one tile."""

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


def contains(tile, box_xywh) -> bool:
    x, y, bw, bh = box_xywh
    return tile[0] <= x and tile[1] <= y and x + bw <= tile[2] and y + bh <= tile[3]


def overlaps(tile, box_xywh) -> bool:
    x, y, bw, bh = box_xywh
    return x < tile[2] and y < tile[3] and x + bw > tile[0] and y + bh > tile[1]
