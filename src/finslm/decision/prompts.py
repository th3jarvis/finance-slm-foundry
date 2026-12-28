"""The decision prompt shown to the student model, locally and on Foundry."""

import string

LETTERS = string.ascii_uppercase


def question_options(cfg: dict, workflow: str, question: str) -> list[str]:
    return cfg["workflows"][workflow]["questions"][question]["options"]


def prompt_content(cfg: dict, workflow: str, text: str, question: str) -> str:
    spec = cfg["workflows"][workflow]["questions"][question]
    options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(spec["options"]))
    return (
        f"Workflow: {workflow}\n\nRecord:\n{text}\n\nQuestion: {question} ({spec['type']})\n"
        f"Options:\n{options}\n\nAnswer with the letter only."
    )


def questions(records: list[dict], limit: int | None = None) -> list[tuple[dict, str, dict]]:
    """(record, question, gold) for every question of every record, in file order, optionally only the first `limit`."""
    jobs = [(r, q, g) for r in records for q, g in r["gold"].items()]
    return jobs if limit is None else jobs[:limit]


def record_request(cfg: dict, workflow: str, batch: int) -> str:
    """The teacher request for one batch of synthetic records; batches cycle through the configured case mixes."""
    wf = cfg["workflows"][workflow]
    mix = cfg["record_mixes"][batch % len(cfg["record_mixes"])]
    return (
        f"Write {cfg['records_per_call']} realistic, varied, fictional records for this setting.\n\n"
        f"Setting: {wf['describe']}\n\nThis batch should contain {mix}. Use fictional company and person names, "
        "vary amounts, wording and formats, and keep each record between 40 and 150 words. Write each record as "
        "the analyst would see it (plain text or simple key: value lines). Do not include any judgement or answer.\n\n"
        f'Return JSON: {{"records": ["record 1 text", "record 2 text", ...]}} '
        f"with exactly {cfg['records_per_call']} records."
    )


def annotation_request(cfg: dict, workflow: str, text: str) -> str:
    """The teacher request for one independent annotation pass over a record."""
    qs = cfg["workflows"][workflow]["questions"]
    listing = "\n".join(f"- {q}: one of {spec['options']}" for q, spec in qs.items())
    return (
        "You are an experienced finance operations analyst. Read the record and answer each question with exactly one "
        f"of the allowed options, using your own judgement.\n\nRecord:\n{text}\n\nQuestions:\n{listing}\n\n"
        "Return JSON with one key per question and the chosen option as the value."
    )
