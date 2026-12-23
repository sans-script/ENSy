"""Lexical controls for the category analyses.

Two properties of a word can produce category-like neighbourhoods without any
category knowledge, and the analyses control for both:

* **Inflection.** ``rise`` and ``rose`` share a lemma; neighbours that are
  inflections of the same lemma raise the category purity for a reason that is
  morphological, not categorial. Lemmas come from the WordNet lemmatizer
  (MILLER, 1995) as packaged in NLTK (BIRD; KLEIN; LOPER, 2009), with the part
  of speech of the word's category (noun, verb); function words, which WordNet
  does not cover, are their own lemma.
* **Frequency.** Word frequency organises static embeddings (GAO et al., 2019;
  MU; VISWANATH, 2018). The PTB count is a small-sample proxy (one million
  words); ``wordfreq`` (SPEER, 2022) gives the Zipf frequency of the word in a
  large multi-source English corpus.
"""
from __future__ import annotations

import numpy as np

POS = {"content_noun": "n", "content_verb": "v"}


def lemmas(items: list[dict]) -> list[str]:
    import nltk

    nltk.download("wordnet", quiet=True)
    from nltk.stem import WordNetLemmatizer

    wnl = WordNetLemmatizer()
    return [wnl.lemmatize(it["word"], POS[it["category"]]) if it["category"] in POS else it["word"]
            for it in items]


def same_lemma_mask(items: list[dict]) -> np.ndarray:
    """N x N boolean matrix, True where two different words share a lemma."""
    lem = np.array(lemmas(items))
    m = lem[:, None] == lem[None, :]
    np.fill_diagonal(m, False)
    return m


def zipf_frequency(items: list[dict]) -> np.ndarray:
    """Zipf frequency (log10 of occurrences per billion words) from wordfreq's
    'large' English list; words absent from it get 0."""
    from wordfreq import zipf_frequency as zf

    return np.array([zf(it["word"], "en", wordlist="large") for it in items], dtype=np.float64)
