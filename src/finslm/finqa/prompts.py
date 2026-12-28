"""The FinQA prompt: the report extract, the question and the answer-format instruction from the config."""


def context(row: dict) -> str:
    table = "\n".join(" | ".join(cell for cell in line) for line in row["table"])
    return " ".join(row["pre_text"]) + "\n\n" + table + "\n\n" + " ".join(row["post_text"])


def prompt_text(row: dict, instruction: str) -> str:
    return f"{context(row)}\n\nQuestion: {row['qa']['question']}\n\n{instruction}"


def messages(row: dict, instruction: str) -> list[dict]:
    return [{"role": "user", "content": prompt_text(row, instruction)}]
