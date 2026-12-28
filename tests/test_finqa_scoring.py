import pytest

from finslm.finqa.scoring import correct, has_answer_line, parse, reward


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Step 1: 10 / 4 = 2.5\nAnswer: 2.5", 2.5),
        ("Answer: 12.5%", 12.5),
        ("Answer: -1,234.5", -1234.5),
        ("Answer: .5", 0.5),
        ("Answer: 3\nAnswer: 4", 4.0),
        ("Answer: yes", "yes"),
        ("Answer: No", "no"),
        ("worked\nthe total is 7 million", 7.0),
        ("", None),
        ("Answer: unknown", None),
        # A digit-free last line falls back to None rather than an earlier number.
        ("Step 1: 3 + 4 = 7\nso it rises", None),
    ],
)
def test_parse(text, expected):
    assert parse(text) == expected


def test_yes_wins_over_numbers_on_the_answer_line():
    assert parse("Answer: yes, 5") == "yes"


@pytest.mark.parametrize(
    ("pred", "gold", "ok"),
    [
        (100.0, 100.5, True),  # within 1%
        (100.0, 102.0, False),
        (25.0, 0.25, True),  # percentage given for a fraction
        (0.25, 25.0, True),  # fraction given for a percentage
        (None, 1.0, False),
        ("yes", "yes", True),
        ("Yes", "yes", True),
        ("no", "yes", False),
        (1.0, "yes", False),
        (0.0, 0.0, True),
        (1e-6, 0.0, False),
    ],
)
def test_correct_with_one_percent_tolerance(pred, gold, ok):
    assert correct(pred, gold, 0.01) is ok


def test_has_answer_line_is_case_insensitive_and_line_anchored():
    assert has_answer_line("work\nanswer: 3")
    assert not has_answer_line("the Answer: 3 is here")


def test_reward_adds_a_format_bonus():
    assert reward("Answer: 5", 5.0, 0.01, 0.1) == pytest.approx(1.1)
    assert reward("Answer: 6", 5.0, 0.01, 0.1) == pytest.approx(0.1)
    # A correct number without the answer line earns nothing.
    assert reward("it is 5", 5.0, 0.01, 0.1) == 0.0
