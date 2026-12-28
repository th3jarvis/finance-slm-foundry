import string

import mlx.core as mx


def prompt_content(cfg, workflow, text, question):
    spec = cfg["workflows"][workflow]["questions"][question]
    options = "\n".join(f"{string.ascii_uppercase[i]}. {o}" for i, o in enumerate(spec["options"]))
    return (f"Workflow: {workflow}\n\nRecord:\n{text}\n\nQuestion: {question} ({spec['type']})\n"
            f"Options:\n{options}\n\nAnswer with the letter only.")


def prompt_ids(tok, cfg, workflow, text, question):
    content = prompt_content(cfg, workflow, text, question)
    return tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, enable_thinking=False)


def letter_ids(tok, n):
    ids = [tok.encode(string.ascii_uppercase[i], add_special_tokens=False) for i in range(n)]
    assert all(len(i) == 1 for i in ids), ids
    return mx.array([i[0] for i in ids])


def option_logprobs(model, ids, letters):
    """Log-probabilities over the option letters only, read from the first answer token."""
    logits = model(mx.array(ids)[None])[0, -1]
    picked = logits[letters]
    return picked - mx.logsumexp(picked)


def option_logprobs_batch(model, seqs, letters):
    """Batched option log-probabilities. Prompts are right-padded, which leaves every real position unchanged in a causal
    model, and only the option-letter rows of the output head are applied to each prompt's last real position.
    letters is a (batch, max_options) array of token ids; padded option slots must be masked out by the caller."""
    lm = getattr(model, "language_model", model)
    lengths = mx.array([len(s) for s in seqs])
    width = max(len(s) for s in seqs)
    hidden = lm.model(mx.array([s + [0] * (width - len(s)) for s in seqs]))
    last = hidden[mx.arange(len(seqs)), lengths - 1]
    head = lm.lm_head.weight if hasattr(lm, "lm_head") else lm.model.embed_tokens.weight
    return (last[:, None, :] * head[letters]).sum(-1)
