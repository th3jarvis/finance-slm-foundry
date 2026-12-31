from finslm.forgery.metrics import auc
from finslm.forgery.tiles import TILE, tile_boxes, yes_probability


def test_tiles_cover_the_page():
    boxes = tile_boxes(1700, 900)
    assert boxes[0] == (0, 0, TILE, TILE)
    assert max(b[2] for b in boxes) == 1700 and max(b[3] for b in boxes) == 900
    assert tile_boxes(500, 400) == [(0, 0, 500, 400)]


def test_yes_probability_pools_case_and_spacing():
    assert yes_probability({"yes": 0.25, " Yes": 0.5, "no": 0.25}) == 0.75
    assert yes_probability({"maybe": 1.0}) == 0.5


def test_auc_counts_ties_as_half():
    assert auc([0, 1], [0.2, 0.8]) == 1.0
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.1, 0.9]) == 0.875
