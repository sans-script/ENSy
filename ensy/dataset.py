"""Lexical samples from the Penn Treebank or the Brown corpus (plan Section 5, steps 1-10).

Source: the free PTB sample distributed with NLTK (WSJ section: 199 files,
3,914 sentences, 100,676 tokens). The full PTB is LDC-licensed; if it becomes
available, point ``ptb_tagged_words`` at it and rebuild -- everything else is
unchanged and the dataset hash will reflect the new source.

Run:  python -m ensy.dataset [--models gpt2,qwen,gemma,olmo,smollm2,bloom] [--out data/dataset.json]
      python -m ensy.dataset --corpus brown --exclude data/dataset.json --content-only \
             --n-per-category 216 --out data/dataset_brown.json   (confirmatory sample)
      add --revisions-from <dataset.json> to load the tokenizers at the recorded commits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import models as M

CATEGORIES = ("content_noun", "content_verb", "function_word")

# PTB tag -> reference partition. Proper nouns (NNP/NNPS) are excluded because
# lower-casing (kept from the first model set, which had an uncased model, so
# the dataset rules stay fixed) would merge them with common words.
TAG_TO_CATEGORY = {
    "NN": "content_noun", "NNS": "content_noun",
    "VB": "content_verb", "VBD": "content_verb", "VBG": "content_verb",
    "VBN": "content_verb", "VBP": "content_verb", "VBZ": "content_verb",
    "DT": "function_word", "PDT": "function_word", "IN": "function_word",
    "CC": "function_word", "TO": "function_word", "MD": "function_word",
    "PRP": "function_word", "PRP$": "function_word", "WDT": "function_word",
    "WP": "function_word", "WP$": "function_word", "WRB": "function_word",
    "EX": "function_word", "RP": "function_word",
}

# PTB tags auxiliaries with VB*; linguistically they are function words, so
# their verb occurrences are counted as function_word (fixed closed list).
AUXILIARIES = frozenset(
    "be am is are was were been being have has had do does did".split()
)

WORD_RE = re.compile(r"^[a-z]+$")
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "dataset.json"


# Brown corpus tags (Francis & Kucera) -> the same reference partition, mapped to
# match the PTB decisions above: pronouns, determiners, prepositions and
# subordinators, conjunctions, modals, wh-words, existential "there", particles
# and "to" are function words; every form of be/have/do is a function word (as
# AUXILIARIES does for PTB); nominal pronouns (PN: "nothing", "everybody") are
# nouns, as PTB tags them NN; post-determiners (AP), qualifiers (QL), adjectives,
# adverbs and numbers are outside the partition, as in PTB. Used only for the
# independent confirmatory sample (docs/PROTOCOL.md).
BROWN_TAG_TO_CATEGORY = {
    "NN": "content_noun", "NNS": "content_noun", "PN": "content_noun",
    "VB": "content_verb", "VBD": "content_verb", "VBG": "content_verb",
    "VBN": "content_verb", "VBZ": "content_verb",
    "AT": "function_word", "ABN": "function_word", "ABX": "function_word",
    "DT": "function_word", "DTI": "function_word", "DTS": "function_word", "DTX": "function_word",
    "IN": "function_word", "CS": "function_word", "CC": "function_word", "TO": "function_word",
    "MD": "function_word", "PPS": "function_word", "PPSS": "function_word", "PPO": "function_word",
    "PPL": "function_word", "PPLS": "function_word", "PP$": "function_word", "PP$$": "function_word",
    "WDT": "function_word", "WPS": "function_word", "WPO": "function_word", "WP$": "function_word",
    "WRB": "function_word", "WQL": "function_word", "EX": "function_word", "RP": "function_word",
}
BROWN_AUX_PREFIXES = ("BE", "HV", "DO")
BROWN_PROPER = ("NP", "NPS")


def brown_tagged_words():
    """Brown corpus as (token, tag) pairs with tags normalised to a PTB-like form:
    title/headline/citation suffixes dropped, foreign words (FW-) and negated or
    contracted forms (tags with * or +) marked out of the partition, proper nouns
    returned as NNP so that the PTB artefact rules apply unchanged."""
    import nltk

    nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    out = []
    for token, tag in brown.tagged_words():
        base = tag.split("-")[0] if not tag.startswith("FW-") else "FW"
        if "*" in base or "+" in base or base == "FW":
            out.append((token, "OTHER")); continue
        if base in BROWN_PROPER:
            out.append((token, "NNP")); continue
        if base.startswith(BROWN_AUX_PREFIXES):
            out.append((token, "AUX")); continue
        out.append((token, base))
    return out


def ptb_tagged_words():
    import nltk

    nltk.download("treebank", quiet=True)
    from nltk.corpus import treebank

    return treebank.tagged_words()


def occurrence_category(word: str, tag: str, tag_map: dict | None = None) -> str:
    if tag == "AUX":  # Brown be/have/do
        return "function_word"
    cat = (tag_map or TAG_TO_CATEGORY).get(tag, "other")
    if cat == "content_verb" and word in AUXILIARIES:
        return "function_word"
    return cat


def lexical_types(tagged, tag_map: dict | None = None) -> tuple[dict[str, Counter], dict[str, str]]:
    """Steps 4-5: occurrences -> lexical types with per-category counts.

    Two fixed artefact rules remove forms that are not free lexical words:
    clitic stems split off by PTB tokenisation (``ca``/``wo`` in ``ca n't``,
    every occurrence precedes ``n't``) and name-internal function forms
    (``de``, ``la``, ``del`` from foreign proper names). The second rule only
    applies to forms whose majority category is function_word, and flags them
    when they occur at least as often as NNP as otherwise, or when most of their
    occurrences sit between two NNP tokens.
    """
    types: dict[str, Counter] = defaultdict(Counter)
    n_total, n_clitic, n_inside_name, n_as_nnp = Counter(), Counter(), Counter(), Counter()
    tagged = list(tagged)
    for idx, (token, tag) in enumerate(tagged):
        if tag in ("NNP", "NNPS"):
            n_as_nnp[token.lower()] += 1
        if tag == "-NONE-" or tag in ("NNP", "NNPS"):
            continue
        w = token.lower()
        if not WORD_RE.match(w):
            continue
        types[w][occurrence_category(w, tag, tag_map)] += 1
        n_total[w] += 1
        nxt = tagged[idx + 1] if idx + 1 < len(tagged) else ("", "")
        prv = tagged[idx - 1] if idx > 0 else ("", "")
        if nxt[0] == "n't":
            n_clitic[w] += 1
        if prv[1].startswith("NNP") and nxt[1].startswith("NNP"):
            n_inside_name[w] += 1
    artefacts = {}
    for w, n in n_total.items():
        if n_clitic[w] == n:
            artefacts[w] = "clitic_stem"
        elif types[w].most_common(1)[0][0] == "function_word" and (
            n_as_nnp[w] >= n or n_inside_name[w] / n > 0.5
        ):
            artefacts[w] = "name_internal"
    return {w: c for w, c in types.items() if w not in artefacts}, artefacts


def disambiguate(types: dict[str, Counter]) -> tuple[dict[str, dict], dict[str, str]]:
    """Step 6: majority category over all occurrences; ties or a majority of
    out-of-partition tags (adjectives, adverbs, ...) exclude the form."""
    kept, excluded = {}, {}
    for w, counts in types.items():
        (top, n1), *rest = counts.most_common()
        if rest and rest[0][1] == n1:
            excluded[w] = "tie"
        elif top == "other":
            excluded[w] = "majority_outside_partition"
        else:
            kept[w] = {
                "category": top,
                "frequency": sum(counts.values()),
                "category_share": n1 / sum(counts.values()),
            }
    return kept, excluded


def single_token_filter(words: dict[str, dict], model_keys, revisions: dict | None = None) -> tuple[dict, dict]:
    """Steps 1-3 and 7: keep forms that are exactly one valid token in every model."""
    revisions = revisions or {}
    tokenizers = {k: M.load_tokenizer(k, revisions.get(k)) for k in model_keys}
    kept, dropped = {}, {}
    for w, meta in words.items():
        ids = {}
        for k, tok in tokenizers.items():
            tid = M.single_token_id(tok, k, w)
            if tid is None:
                dropped[w] = k
                break
            ids[k] = tid
        else:
            kept[w] = {**meta, "token_ids": ids}
    return kept, dropped


def balance(words: dict[str, dict], categories=CATEGORIES, n_per_category: int | None = None) -> tuple[list[dict], dict]:
    """Step 9: equal count per category = size of the smallest category (or a
    fixed ``n_per_category``); within a category the most frequent forms are kept
    (ties broken alphabetically)."""
    by_cat = {c: [] for c in categories}
    for w, meta in words.items():
        if meta["category"] in by_cat:
            by_cat[meta["category"]].append((w, meta))
    available = {c: len(v) for c, v in by_cat.items()}
    n = min(available.values())
    if n_per_category is not None:
        if n_per_category > n:
            raise ValueError(f"only {n} forms in the smallest category, {n_per_category} requested")
        n = n_per_category
    items = []
    for c in categories:
        ranked = sorted(by_cat[c], key=lambda wm: (-wm[1]["frequency"], wm[0]))[:n]
        items.extend({"word": w, **meta} for w, meta in ranked)
    items.sort(key=lambda it: (CATEGORIES.index(it["category"]), it["word"]))
    return items, available


def dataset_hash(items: list[dict], model_keys) -> str:
    canonical = json.dumps(
        {"models": sorted(model_keys), "items": items}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build(model_keys=tuple(M.MODELS), corpus: str = "ptb", exclude: Path | None = None,
          content_only: bool = False, n_per_category: int | None = None,
          revisions_from: Path | None = None) -> dict:
    """``corpus="brown"`` with ``exclude`` set to the PTB dataset builds the
    independent confirmatory sample: same rules, a different corpus, and no word
    in common with the excluded dataset (docs/PROTOCOL.md)."""
    tagged = brown_tagged_words() if corpus == "brown" else ptb_tagged_words()
    types, artefacts = lexical_types(tagged, BROWN_TAG_TO_CATEGORY if corpus == "brown" else None)
    words, excluded = disambiguate(types)
    excluded_words = set()
    if exclude is not None:
        excluded_words = {it["word"] for it in load(exclude)["items"]}
        words = {w: m for w, m in words.items() if w not in excluded_words}
    if revisions_from is not None:  # rebuild at the commits recorded in an earlier build
        recorded = load(revisions_from)["models"]
        revisions = {k: recorded[k]["revision"] for k in model_keys}
    else:
        revisions = {k: M.resolved_revision(k) for k in model_keys}  # tokenizer and record share one commit
    unresolved = sorted(k for k, r in revisions.items() if r is None)
    single, dropped = single_token_filter(words, model_keys, revisions)
    categories = ("content_noun", "content_verb") if content_only else CATEGORIES
    items, available = balance(single, categories, n_per_category)
    complete = set(model_keys) == set(M.MODELS) and not unresolved
    return {
        "name": ("ENSy lexical dataset derived from the Penn Treebank" if corpus == "ptb" else
                 "ENSy confirmatory lexical dataset derived from the Brown corpus"),
        "version": "2.1.2",
        "frozen": complete,
        "note": None if complete else
            (f"PROVISIONAL: revision not resolved for {', '.join(unresolved)}; not valid for experiments" if unresolved
             else f"PROVISIONAL: built without all {len(M.MODELS)} tokenizers; not valid for experiments"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build": _git_state(),
        "source": ("nltk.corpus.treebank (PTB WSJ sample)" if corpus == "ptb" else
                   "nltk.corpus.brown (Brown corpus, Francis and Kucera)"),
        **({"excluded_words_from": str(exclude), "excluded_words": len(excluded_words)} if exclude is not None else {}),
        "models": {k: {"hf_id": M.MODELS[k].hf_id, "revision": revisions[k],
                       "surface_form": "' '+word" if M.MODELS[k].space_prefix else "word"}
                   for k in model_keys},
        "rules": {
            "normalisation": "lower-case, alphabetic only, proper nouns (NNP/NNPS) excluded",
            "artefacts": "clitic stems (always before n't) excluded; function-word forms "
                         "that are name-internal (NNP count >= other count, or >50% of "
                         "occurrences between two NNP tokens) excluded",
            "tag_map": TAG_TO_CATEGORY if corpus == "ptb" else BROWN_TAG_TO_CATEGORY,
            "auxiliaries_as_function_words": (sorted(AUXILIARIES) if corpus == "ptb" else
                                              "Brown tags beginning with BE, HV or DO"),
            "disambiguation": (f"majority category over all {'PTB' if corpus == 'ptb' else 'Brown'} "
                               "occurrences; ties and out-of-partition majorities excluded"),
            "single_token": "exactly one id, add_special_tokens=False, not unk/special, "
                            "decodes back to the word, in every model",
            "balancing": ("n per category = min category size; most frequent forms kept" if n_per_category is None
                          else f"{n_per_category} per category, most frequent forms kept"),
            **({"categories": "content words only (nouns and verbs); see docs/PROTOCOL.md"} if content_only else {}),
        },
        "counts": {
            ("ptb_tokens" if corpus == "ptb" else "corpus_tokens"): len(tagged),
            "lexical_types": len(types) + len(artefacts),
            "excluded_artefacts": artefacts,
            "after_disambiguation": len(words),
            "excluded_tie": sum(v == "tie" for v in excluded.values()),
            "excluded_outside_partition": sum(v != "tie" for v in excluded.values()),
            "dropped_multi_token": {k: sum(v == k for v in dropped.values()) for k in model_keys},
            "single_token_per_category": available,
            "N": len(items),
        },
        "N": len(items),
        "dataset_hash": dataset_hash(items, model_keys),
        "items": items,
    }


def load(path: Path = DEFAULT_OUT) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = dataset_hash(data["items"], data["models"].keys())
    if expected != data["dataset_hash"]:
        raise ValueError(f"dataset hash mismatch in {path}")
    return data


def _git_state() -> dict:
    """Commit and working-tree state of the code that built the file."""
    import subprocess

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                              "ensy"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        sha, dirty = None, None
    return {"commit_sha": sha, "code_dirty": dirty}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=",".join(M.MODELS))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--corpus", choices=("ptb", "brown"), default="ptb")
    ap.add_argument("--exclude", type=Path, default=None, help="dataset whose words are left out")
    ap.add_argument("--content-only", action="store_true", help="nouns and verbs only")
    ap.add_argument("--n-per-category", type=int, default=None)
    ap.add_argument("--revisions-from", type=Path, default=None,
                    help="load each tokenizer at the revision recorded in this dataset file")
    args = ap.parse_args(argv)
    keys = tuple(args.models.split(","))
    ds = build(keys, args.corpus, args.exclude, args.content_only, args.n_per_category, args.revisions_from)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ds, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(ds["counts"], indent=1))
    print(f"N={ds['N']} hash={ds['dataset_hash'][:12]} frozen={ds['frozen']} -> {args.out}")


if __name__ == "__main__":
    main()
