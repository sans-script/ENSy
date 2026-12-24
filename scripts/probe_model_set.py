"""How large is the balanced dataset for a candidate set of models?

For each candidate checkpoint: the single-token check of ensy.models on every
disambiguated PTB form, the tying flag from config.json, and the balanced N
(3 x the smallest category) for the full set and for every subset of size >= 3.
Nothing in data/ or results/ is changed.

    python scripts/probe_model_set.py > probe.txt
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ensy import dataset as D, models as M  # noqa: E402

CANDIDATES = {
    "gpt2": M.ModelSpec("gpt2", "openai-community/gpt2", "decoder", True, ("wte.weight",)),
    "qwen_base": M.ModelSpec("qwen_base", "Qwen/Qwen2.5-0.5B", "decoder", True, ("embed_tokens.weight",)),
    "gemma1": M.ModelSpec("gemma1", "google/gemma-2b", "decoder", True, ("embed_tokens.weight",), gated=True),
    "olmo1b": M.ModelSpec("olmo1b", "allenai/OLMo-1B-hf", "decoder", True, ("embed_tokens.weight",)),
    "smollm2": M.ModelSpec("smollm2", "HuggingFaceTB/SmolLM2-360M", "decoder", True, ("embed_tokens.weight",)),
    "bloom": M.ModelSpec("bloom", "bigscience/bloom-560m", "decoder", True, ("word_embeddings.weight",)),
}
M.MODELS.update(CANDIDATES)

words, _ = D.disambiguate(D.lexical_types(D.ptb_tagged_words())[0])
ok, info = {}, {}
for k, spec in CANDIDATES.items():
    try:
        tok = M.load_tokenizer(k)
    except Exception as e:  # gated or missing
        print(f"{k}: tokenizer not loaded ({type(e).__name__}: {str(e)[:120]})")
        continue
    ok[k] = {w for w in words if M.single_token_id(tok, k, w) is not None}
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(spec.hf_id, token=M.hf_token())
        info[k] = {"tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
                   "vocab_size": getattr(cfg, "vocab_size", None),
                   "max_position_embeddings": getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", None))}
    except Exception as e:
        info[k] = {"config_error": str(e)[:120]}
    print(k, info[k], "single-token forms:", len(ok[k]))


def n_balanced(keys):
    common = set.intersection(*(ok[k] for k in keys))
    per = {c: sum(words[w]["category"] == c for w in common) for c in D.CATEGORIES}
    return 3 * min(per.values()), per


keys = list(ok)
print("\nfull set", keys, n_balanced(keys))
for r in range(len(keys) - 1, 2, -1):
    for sub in itertools.combinations(keys, r):
        print(r, sub, n_balanced(sub)[0])
