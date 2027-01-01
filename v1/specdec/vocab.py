"""Check the assumption that the draft and target share token ids."""

from __future__ import annotations


def check_shared_vocab(target_tokenizer, draft_tokenizer, vocab_size: int) -> None:
    """Raise unless ids 0..vocab_size-1 mean the same token in both tokenizers.

    Comparing p(x) with q(x) is meaningless if id x is a different token in each model.
    """
    ids = list(range(vocab_size))
    target = target_tokenizer.convert_ids_to_tokens(ids)
    draft = draft_tokenizer.convert_ids_to_tokens(ids)
    bad = [i for i in ids if target[i] is None or target[i] != draft[i]]
    if bad:
        i = bad[0]
        raise ValueError(
            f"{len(bad)} of {vocab_size} token ids differ; "
            f"first is {i}: target {target[i]!r}, draft {draft[i]!r}"
        )
