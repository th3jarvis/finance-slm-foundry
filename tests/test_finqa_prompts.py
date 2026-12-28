from finslm.config import load_config
from finslm.finqa.program import fmt, worked_steps
from finslm.finqa.prompts import context, messages, prompt_text

ROW = {
    "pre_text": ["revenue rose .", "costs fell ."],
    "post_text": ["all figures in $ millions ."],
    "table": [["", "2019", "2018"], ["revenue", "$ 120", "$ 100"], ["costs", "( 30 )", "40"]],
    "qa": {
        "question": "what was the percent change in revenue from 2018 to 2019?",
        "program": "subtract(120, 100), divide(#0, 100)",
        "exe_ans": 0.2,
    },
}


def test_context_layout():
    assert context(ROW) == (
        "revenue rose . costs fell .\n\n | 2019 | 2018\nrevenue | $ 120 | $ 100\ncosts | ( 30 ) | 40\n\n"
        "all figures in $ millions ."
    )


def test_prompt_text_uses_the_configured_instruction_verbatim():
    instruction = load_config("configs/finqa/base.yaml")["instruction"]
    assert instruction == (
        "Answer the question using the report extract above. Work it out briefly, then give the final result on the "
        'last line as "Answer: <number>" (or "Answer: yes" or "Answer: no"). Give percentages as numbers without the '
        "% sign."
    )
    text = prompt_text(ROW, instruction)
    assert text == f"{context(ROW)}\n\nQuestion: {ROW['qa']['question']}\n\n{instruction}"
    assert messages(ROW, instruction) == [{"role": "user", "content": text}]


def test_worked_steps_converts_fraction_to_percentage():
    assert (
        worked_steps(ROW)
        == "Step 1: 120 - 100 = 20\nStep 2: 20 / 100 = 0.2\nAs a percentage: 0.2 * 100 = 20\nAnswer: 20"
    )


def test_worked_steps_table_ops_and_rejections():
    row = {**ROW, "qa": {"question": "total revenue?", "program": "table_sum(revenue, none)", "exe_ans": 220.0}}
    assert worked_steps(row) == "Step 1: sum of the 'revenue' row (120, 100) = 220\nAnswer: 220"
    wrong = {**ROW, "qa": {"question": "q", "program": "add(1, 2)", "exe_ans": 4.0}}
    assert worked_steps(wrong) is None
    unknown = {**ROW, "qa": {"question": "q", "program": "median(1, 2)", "exe_ans": 1.5}}
    assert worked_steps(unknown) is None


def test_fmt():
    assert fmt(1234567.0) == "1,234,567"
    assert fmt(0.123456789) == "0.12346"
    assert fmt("yes") == "yes"
