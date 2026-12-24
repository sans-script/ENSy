"""Vocabulary overlap (Jaccard) between the tokenizers of the model set.

Tokens are compared as text (convert_tokens_to_string), so the space marker
of byte-level BPE and of SentencePiece both become a real space; special
tokens are left out. The raw-string comparison understates Gemma's overlap.

    python scripts/vocab_overlap.py
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transformers import AutoTokenizer  # noqa: E402

from ensy.models import hf_token  # noqa: E402

IDS = {"gpt2": "openai-community/gpt2", "qwen": "Qwen/Qwen2.5-0.5B", "gemma1": "google/gemma-2b",
       "olmo": "allenai/OLMo-1B-hf", "smollm2": "HuggingFaceTB/SmolLM2-360M",
       "bloom": "bigscience/bloom-560m"}
V = {}
for k, h in IDS.items():
    t = AutoTokenizer.from_pretrained(h, token=hf_token())
    V[k] = {t.convert_tokens_to_string([s]) for s in t.get_vocab() if s not in t.all_special_tokens}
for a, b in itertools.combinations(V, 2):
    i = len(V[a] & V[b])
    print(f"{a}-{b}: shared {i}, jaccard {i / len(V[a] | V[b]):.3f}")
