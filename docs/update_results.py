#!/usr/bin/env python3
"""Write the results tables and plots into DOCS.tex from results/*.json.

Every number in the paper's results section is generated here, never typed by
hand. Regions are delimited in DOCS.tex by the comment lines

    % BEGIN:<name>
    % END:<name>

and each region holds one complete LaTeX float (table* or figure*), caption and
label included.

Run:  python docs/update_results.py [--hash 40863cdefcb4]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "DOCS.tex"

MODELS = {"gpt2": "GPT-2", "qwen": "Qwen 2.5 0.5B", "gemma": "Gemma 2B", "olmo": "OLMo 1B", "smollm2": "SmolLM2 360M", "bloom": "BLOOM 560M"}
LABS = {"gpt2": "OpenAI", "qwen": "Alibaba", "gemma": "Google", "olmo": "AI2", "smollm2": "Hugging Face", "bloom": "BigScience"}
ALGOS = {"pca": "PCA", "tsne": "t-SNE ($p=5$)", "tsne_p30": "t-SNE ($p=30$)", "umap": "UMAP", "isomap": "Isomap"}
ALGO_PLAIN = {"pca": "PCA", "tsne": "t-SNE p=5", "tsne_p30": "t-SNE p=30", "umap": "UMAP", "isomap": "Isomap"}
K_MAIN = 10
N = 0  # number of words, set from data/dataset.json in main()


def num(v: float, signed: bool = False, d: int = 3) -> str:
    """A number for a table: math minus, and no sign on a value that rounds to zero."""
    if round(v, d) == 0:
        return f"{0:.{d}f}"
    if signed:
        return f"${'-' if v < 0 else '+'}{abs(v):.{d}f}$"
    return f"${v:.{d}f}$" if v < 0 else f"{v:.{d}f}"


def tt(text: str) -> str:
    """Monospace text with LaTeX special characters escaped."""
    return r"\texttt{" + re.sub(r"([_%&#$])", r"\\\1", text) + "}"


def load(kind: str, h: str) -> dict:
    return json.loads((ROOT / "results" / f"{kind}_{h}.json").read_text(encoding="utf-8"))


def at_k(curves, k):
    return next(c for c in curves if c["K"] == k)


SAMPLE_NAMES = {"37ad3d560734": "Exploratory sample", "cd8ff9c81179": "Confirmatory sample"}


def provenance(r: dict) -> str:
    """Source line of a table: the sample, the result file, commit and environment."""
    env = r["environment"]
    clean = "clean" if env["working_tree_dirty"] is False else "modified"
    sample = SAMPLE_NAMES.get(r["dataset_hash"][:12])
    return ((f"{sample}. " if sample else "") + f"Source: {tt('results/' + r['kind'] + '_' + r['dataset_hash'][:12] + '.json')}, commit "
            f"{tt((env['commit_sha'] or '?')[:8])} ({clean} working tree), Python {env['python']}, "
            f"scikit-learn {env['scikit_learn']}, umap-learn {env['umap_learn']}, seed {r['seed']}, "
            f"extraction: {r['extraction']}"
            + (f", {env['processor']}, OpenBLAS kernels "
               f"{'/'.join(sorted({t['architecture'] for t in env['threadpools'] if t.get('architecture')}))}"
               if env.get("threadpools") else "") + ".")


def table(name: str, caption: str, header: list[str], rows: list[list[str]], note: str | None = None,
          spec: str | None = None) -> str:
    """A full-width booktabs table float, caption above (IEEE), note below the rules."""
    spec = spec or "l" * len(header)
    lines = [r"\begin{table*}[tp]", r"\centering",
             rf"\caption{{{caption}}}\label{{tab:{name}}}",
             # wide tables: smaller type and tighter columns so they fit the text width
             r"\scriptsize\setlength{\tabcolsep}{3pt}" if len(header) > 8 else r"\footnotesize",
             rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular*}"]
    if note:
        lines.append(r"\par\vspace{3pt}\parbox{\textwidth}{\scriptsize \emph{" + note + "}}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def table_main(r: dict, name: str = "main", title: str | None = None) -> str:
    rows = []
    for c in r["configs"]:
        m = at_k(c["curves"], K_MAIN)
        noise = c.get("b_nx_noise")
        rows.append([MODELS[c["model"]], ALGOS[c["algorithm"]], num(m["trustworthiness"]), num(m["continuity"]),
                     num(m["Q_NX"]), num(m["R_NX"]), num(m["B_NX"], True), num(m["B_TC"], True),
                     num(c["curves_full"]["AUC_lnK"]) if c.get("curves_full") else "--",
                     num(noise["sd"]) if noise else "--"])
    base = r.get("baselines", {})
    note = ""
    if base:
        iid = {k: np.mean([b["iid"][k]["mean"] for b in base.values()]) for k in ("trustworthiness", "Q_NX", "R_NX", "AUC_lnK")}
        bsd = max(b["iid"]["B_NX"]["sd"] for b in base.values())
        lin = [b["random_linear"]["B_NX"]["mean"] for b in base.values()]
        where = (r"Random layouts (Table~\ref{tab:baselines})" if name == "main" else
                 r"Random layouts of this sample (same file, key \texttt{baselines}; exploratory values in "
                 r"Table~\ref{tab:baselines})")
        note = (f"{where}: i.i.d.\\ points give $M_T \\approx {iid['trustworthiness']:.2f}$, "
                f"$Q_{{NX}} \\approx {iid['Q_NX']:.3f}$, $R_{{NX}} \\approx {iid['R_NX']:.3f}$, AUC $\\approx {iid['AUC_lnK']:.3f}$ "
                f"and $B_{{NX}}$ within $\\pm {2 * bsd:.3f}$ (2 SD); a random linear projection gives $B_{{NX}}$ from "
                f"${min(lin):+.3f}$ to ${max(lin):+.3f}$. "
                "$\\sigma_\\epsilon$: SD of $B_{NX}(10)$ when the reference vectors receive noise of norm 0.01 "
                "and the layout is kept. ")
    return table(name, title or "Co-Ranking Metrics at $K = 10$ and Area Under $R_{NX}(K)$ for Every Model and Projection",
                 ["Model", "Algorithm", "$M_T$", "$M_C$", "$Q_{NX}$", "$R_{NX}$", "$B_{NX}$", "$B_{TC}$",
                  r"AUC$_{\ln K}$", r"$\sigma_\epsilon(B_{NX})$"],
                 rows, note + provenance(r))


def table_baselines(r: dict) -> str:
    rows = []
    for mk, b in r["baselines"].items():
        for name, label in (("iid", "i.i.d. points"), ("random_linear", "random linear")):
            v = b[name]
            rows.append([MODELS[mk], label, num(v["trustworthiness"]["mean"]), num(v["Q_NX"]["mean"]),
                         num(v["B_NX"]["mean"], True), num(v["AUC_lnK"]["mean"]), num(v["knn_purity"]["mean"]),
                         num(v["separation_auc"]["mean"]), num(v["silhouette"]["mean"], True),
                         num(v["stress_sn"]["mean"]), num(v["distance_pearson"]["mean"], True)])
    return table("baselines", "Every Measure on Layouts Without Learned Structure",
                 ["Model", "Layout", "$M_T$", "$Q_{NX}$", "$B_{NX}$", r"AUC$_{\ln K}$", r"$h_{10}$",
                  r"$A_{\mathrm{sep}}$", "$s$", r"$\mathrm{SNS}$", "$r_D$"], rows,
                 "Means over 10 seeds. "
                 f"i.i.d.: {N} Gaussian points in $\\mathbb{{R}}^3$, unrelated to the data; random linear: projection of the "
                 "vectors on a random orthonormal 3-D basis. $K=10$. " + provenance(r))


def table_highdim(r: dict) -> str:
    pca_var = {c["model"]: sum(c["diagnostics"]["explained_variance_ratio"])
               for c in r["configs"] if c["algorithm"] == "pca"}
    dims = {c["model"]: c["embedding_dim"] for c in r["configs"]}
    rows = []
    for mk, o in r["original_space"].items():
        u, cen = o["as_used"], o["centred"]
        tied = (o.get("config") or {}).get("tie_word_embeddings")
        rows.append([MODELS[mk], str(dims[mk]), num(u["mean_cosine"], True), num(u["distance_cv"]),
                     f"{num(u['hubness_skewness'], d=2)} / {u['hubness_max']}",
                     f"{num(cen['hubness_skewness'], d=2)} / {cen['hubness_max']}",
                     f"{100 * (1 - o['knn_overlap_centred']):.0f}\\%",
                     num(u["knn_purity"]), num(u["separation_auc"]),
                     f"{num(o['silhouette_cosine'], True)} / {num(o['silhouette_euclidean'], True)}",
                     f"{100 * pca_var[mk]:.1f}\\%", "yes" if tied else "no" if tied is not None else "?"])
    return table("highdim", "The Original Spaces: Anisotropy, Hubs, Category Structure and PCA Variance",
                 ["Model", "$d$", r"$\overline{\cos}$", "CV$_D$", "Hubs", "Hubs, centred", r"$\Delta$10-NN",
                  r"$h_{10}$", r"$A_{\mathrm{sep}}$", "$s$ (cos / eucl.)", "PCA var.", "Tied"], rows,
                 r"$\overline{\cos}$: mean pairwise cosine; CV$_D$: coefficient of variation of the pairwise distances "
                 r"(concentration); Hubs: skewness of the 10-occurrence / largest 10-occurrence \cite{r35}; "
                 r"$\Delta$10-NN: share of the 10 nearest neighbours that change when the mean vector is removed; $h_{10}$: "
                 r"10-NN category purity (chance $1/3$); $A_{\mathrm{sep}}$: rank separation of the categories (chance 0.5); "
                 r"$s$: Silhouette; PCA var.: variance of the three leading components; Tied: input matrix shared with "
                 r"the output layer (\texttt{config.json}). " + provenance(r))


def table_category(r: dict) -> str:
    rows = []
    orig = r["original_space"]
    for c in r["configs"]:
        q, o = c["quality"], orig[c["model"]]["as_used"]
        rows.append([MODELS[c["model"]], ALGOS[c["algorithm"]],
                     f"{num(o['knn_purity'])} $\\to$ {num(q['knn_purity'])}",
                     f"{num(o['separation_auc'])} $\\to$ {num(q['separation_auc'])}",
                     num(c["silhouette_projected"], True), num(q["davies_bouldin"])])
    return table("category", "Category Structure in the Original Space and in Each Projection",
                 ["Model", "Algorithm", r"$h_{10}$: $\mathbb{R}^d \to \mathbb{R}^3$",
                  r"$A_{\mathrm{sep}}$: $\mathbb{R}^d \to \mathbb{R}^3$", "$s$ (3-D)", "$DB$ (3-D)"], rows,
                 r"$h_{10}$ (local) and $A_{\mathrm{sep}}$ (global, rank-based) are computed the same way in both "
                 r"spaces and do not depend on the spread of the distances; the Silhouette and $DB$ do, so they are "
                 r"reported for the projections only. " + provenance(r))


def table_scope(r: dict) -> str:
    """Global structure and local density (ensy/quality.py) for the main matrix."""
    rows = []
    for c in r["configs"]:
        q = c["quality"]
        d = next(d for d in q["density"] if d["K"] == K_MAIN)
        rows.append([MODELS[c["model"]], ALGOS[c["algorithm"]], num(q["stress_sn"]),
                     num(q["distance_pearson"], True), num(q["distance_spearman"], True),
                     num(d["density_spearman"], True), num(d["density_pearson"], True)])
    base = r.get("baselines", {})
    sns = [b[k]["stress_sn"]["mean"] for b in base.values() for k in ("iid", "random_linear")]
    note = (f"Random layouts reach SNS {min(sns):.3f} to {max(sns):.3f} (Table~\\ref{{tab:baselines}}): with "
            "concentrated original distances the optimal SNS equals $\\sqrt{1-c^2}$, $c$ the cosine between the two "
            "distance vectors, so it mostly measures how uniform the projected distances are. " if sns else "")
    return table("scope", "Global Structure and Local Density for Every Model and Projection",
                 ["Model", "Algorithm", r"$\mathrm{SNS}$", "$r_D$", r"$\rho_D$",
                  rf"$\rho_{{\mathrm{{dens}}}}(K{{=}}{K_MAIN})$", rf"$r_{{\mathrm{{dens}}}}(K{{=}}{K_MAIN})$"],
                 rows, note + r"$r_D$, $\rho_D$: Pearson and Spearman correlation of all pairwise distances; "
                 r"$\rho_{\mathrm{dens}}$, $r_{\mathrm{dens}}$: Spearman and Pearson correlation of the log local radius "
                 r"(one point ejected far from the cloud dominates the Pearson value). " + provenance(r))


def _sens_index(sens: dict) -> dict:
    """(model, algorithm key as in the main matrix) -> sensitivity config."""
    out = {}
    for c in sens["configs"]:
        alg = "tsne_p30" if c["algorithm"] == "tsne" and c["overrides"].get("perplexity") == 30.0 else c["algorithm"]
        out[(c["model"], alg)] = c
    return out


def table_robustness(rob: dict, main: dict, sens: dict) -> str:
    """B_NX(10) and Q_NX(10) under each variant: mean over the five seeds with the
    range for B_NX (its sign is the claim), a single value for Isomap."""
    canon = {(c["model"], c["algorithm"]): c for c in main["configs"]}
    S = _sens_index(sens)
    var = {(c["model"], c["algorithm"], c["variant"]): c for c in rob["configs"]}

    def cell_b(v):  # aggregate dict
        if v is None:
            return "--"
        if v.get("n", 1) == 1 or v["min"] == v["max"]:
            return f"${v['mean']:+.3f}$"
        return f"${v['mean']:+.3f}$ {{\\tiny $[{v['min']:+.3f}, {v['max']:+.3f}]$}}"

    def cell_q(v):
        if v is None:
            return "--"
        return f"{v['mean']:.3f}" + ("" if v.get("n", 1) == 1 or v["sd"] == 0 else f"$\\pm${v['sd']:.3f}")

    def one(x):
        return {"mean": x, "sd": 0.0, "min": x, "max": x, "n": 1}

    rows_b, rows_q = [], []
    for (mk, alg), c in canon.items():
        if alg == "pca":
            continue
        k10 = at_k(c["curves"], K_MAIN)
        sc = S.get((mk, alg))
        can_b = sc and at_k(sc["curves"], K_MAIN)["B_NX"] or one(k10["B_NX"])
        can_q = sc and at_k(sc["curves"], K_MAIN)["Q_NX"] or one(k10["Q_NX"])
        cr_b = sc["centred_reference"]["B_NX"] if sc and sc.get("centred_reference") else (
            one(c["centred_reference"]["B_NX"]) if c.get("centred_reference") else None)
        cr_q = sc["centred_reference"]["Q_NX"] if sc and sc.get("centred_reference") else (
            one(c["centred_reference"]["Q_NX"]) if c.get("centred_reference") else None)
        vb = [var[(mk, alg, v)]["K10"]["B_NX"] if (mk, alg, v) in var else None for v in ("centred", "euclidean", "exact")]
        vq = [var[(mk, alg, v)]["K10"]["Q_NX"] if (mk, alg, v) in var else None for v in ("centred", "euclidean", "exact")]
        rows_b.append([MODELS[mk], ALGOS[alg], cell_b(can_b), cell_b(cr_b)] + [cell_b(v) for v in vb])
        rows_q.append([MODELS[mk], ALGOS[alg], cell_q(can_q), cell_q(cr_q)] + [cell_q(v) for v in vq])
    head = ["Model", "Algorithm", "Canonical", "Centred ref., same layout", "Centred, re-projected",
            "Euclidean metric", "Exact t-SNE"]
    seeds = ", ".join(map(str, rob.get("seeds", [])))
    note = (f"t-SNE and UMAP: mean over the seeds \\{{{seeds}\\}} with the smallest and largest value; Isomap is "
            f"deterministic. Centred: mean vector of the {N} words removed, then renormalised (cosine is not "
            "invariant to translation). Euclidean: Euclidean instead of cosine inside t-SNE, UMAP and Isomap "
            "(scikit-learn's t-SNE squares non-Euclidean distances). Exact: t-SNE with the exact gradient instead "
            "of Barnes-Hut. ")
    a = table("robustness", r"Robustness of $B_{NX}(10)$ to Preprocessing and Algorithmic Choices", head, rows_b,
              note + provenance(rob))
    b = table("robustness-q", r"Robustness of $Q_{NX}(10)$ to Preprocessing and Algorithmic Choices", head, rows_q,
              r"Mean $\pm$ sample standard deviation over the same seeds. " + provenance(rob))
    return a + "\n\n" + b


def table_two_d(r: dict) -> str:
    """The same measures on a genuine 2-D projection (same parameters,
    n_components = 2) next to the 3-D one."""
    rows = []
    pair = lambda a, b, signed=False: f"{num(a, signed)} / {num(b, signed)}"
    for c in r["configs"]:
        t, m, q = c.get("two_d"), at_k(c["curves"], K_MAIN), c["quality"]
        if not t:
            continue
        rows.append([MODELS[c["model"]], ALGOS[c["algorithm"]], pair(m["trustworthiness"], t["trustworthiness"]),
                     pair(m["Q_NX"], t["Q_NX"]), pair(m["B_NX"], t["B_NX"], True),
                     pair(c["curves_full"]["AUC_lnK"], t["AUC_lnK"]),
                     pair(q["knn_purity"], t["knn_purity"]), pair(q["separation_auc"], t["separation_auc"]),
                     pair(c["silhouette_projected"], t["silhouette"], True)])
    return table("twod", "The Main Measures in Three and in Two Dimensions ($K = 10$)",
                 ["Model", "Algorithm", "$M_T$", "$Q_{NX}$", "$B_{NX}$", r"AUC$_{\ln K}$", r"$h_{10}$",
                  r"$A_{\mathrm{sep}}$", "$s$"], rows,
                 "Each cell: 3-D / 2-D. The 2-D layouts are separate runs with the same parameters and "
                 "n\\_components = 2, not the first two axes of the 3-D layout. " + provenance(r))


def table_unambiguous(r: dict) -> str:
    """Category structure among the words whose PTB category is unambiguous."""
    lex = r.get("lexical", {})
    rows = []
    orig = r["original_space"]
    pair = lambda a, b: f"{num(a)} / {num(b)}"
    for mk in MODELS:
        if mk not in orig or "unambiguous" not in orig[mk]:
            continue
        o, u = orig[mk]["as_used"], orig[mk]["unambiguous"]
        rows.append([MODELS[mk], r"original ($\mathbb{R}^d$)", pair(o["knn_purity"], u["knn_purity"]),
                     pair(o["separation_auc"], u["separation_auc"])])
        for c in (c for c in r["configs"] if c["model"] == mk):
            q, lu = c["quality"], c["lexical_controls"]["unambiguous"]
            rows.append(["", ALGOS[c["algorithm"]], pair(q["knn_purity"], lu["knn_purity"]),
                         pair(q["separation_auc"], lu["separation_auc"])])
    per = lex.get("unambiguous_per_category", {})
    n = sum(per.values())
    return table("unambiguous", "Category Structure Among the Words With an Unambiguous Category",
                 ["Model", "Space", r"$h_{10}$: all / unambiguous", r"$A_{\mathrm{sep}}$: all / unambiguous"], rows,
                 f"Unambiguous: the word's category covers at least {int(100 * lex.get('unambiguous_share', 0.9))}\\% of "
                 f"its PTB occurrences ({n} of {N} words: {per.get('content_noun', '?')} nouns, "
                 f"{per.get('content_verb', '?')} verbs, {per.get('function_word', '?')} function words). Ranks are "
                 "recomputed inside the subset. Chance: $h_{10} \\approx 1/3$, $A_{\\mathrm{sep}} = 0.5$. " + provenance(r))


def table_lexical(r: dict) -> str:
    """Lemma and frequency controls of the category structure in the original space."""
    lex = r.get("lexical", {})
    rows = []
    for mk in MODELS:
        o = r["original_space"].get(mk)
        if not o or "lemma" not in o:
            continue
        f, fw, lm = o["frequency"], o["frequency_wordfreq"], o["lemma"]
        rows.append([MODELS[mk], num(o["as_used"]["knn_purity"]), num(lm["knn_purity_excluding_lemma_within"]),
                     f"{100 * lm['knn_same_lemma_fraction']:.1f}\\%",
                     num(fw["tercile_purity"]), f"{num(fw['category_purity_across_terciles'])} ({num(fw['chance_across_terciles'])})",
                     num(f["tercile_purity"]), f"{num(f['category_purity_across_terciles'])} ({num(f['chance_across_terciles'])})"])
    return table("lexical", "Is the Category Structure an Inflection or Frequency Structure? (Original Space, $K = 10$)",
                 ["Model", r"$h_{10}$", r"\shortstack[l]{$h_{10}$, no\\inflection}", r"\shortstack[l]{Same lemma\\in 10-NN}",
                  r"\shortstack[l]{Zipf tercile\\purity}", r"\shortstack[l]{$h_{10}$ across Zipf\\terciles (chance)}",
                  r"\shortstack[l]{PTB tercile\\purity}", r"\shortstack[l]{$h_{10}$ across PTB\\terciles (chance)}"], rows,
                 f"No inflection: words of the same category that share a lemma (WordNet lemmatizer, "
                 f"{lex.get('lemmatizer', 'NLTK')}) removed from the candidate neighbours; "
                 f"{lex.get('same_lemma_pairs', '?')} word pairs share a lemma. Tercile purity: share of the 10 "
                 "neighbours in the same frequency tercile (chance about 1/3). $h_{10}$ across terciles: category "
                 "purity counted only over neighbours from another tercile; in brackets its chance level, below "
                 "1/3 because the categories are spread unevenly over the terciles. Zipf: wordfreq "
                 f"{lex.get('wordfreq', '')} \\cite{{r48}}, the primary control; PTB: counts in the one-million-word "
                 f"sample (Spearman correlation with Zipf {lex.get('spearman_ptb_zipf', float('nan')):.2f}). "
                 + provenance(r))


Z_RULE = 2.935  # two-sided Bonferroni over the 15 pairs of one configuration: z_(1 - 0.05/30)


def _jk_se(v: dict) -> float:
    """Delete-d jackknife SE of the full-sample difference (stored as a 1.96 interval)."""
    return (v["jk_hi"] - v["jk_lo"]) / (2 * 1.96)


def _ordered(rep: dict, metric: str = "Q_NX") -> bool:
    """The rule of the paper (docs/review/ROUND4_SIX_MODELS.md): an ordering is
    stated only if the re-projection mean +- 2.935 SD and the full-sample
    difference +- 2.935 jackknife SE both exclude zero, with the same sign.
    (Round 3 used the first interval alone, which understates the sampling
    error of the full-sample value by the delete-d factor, 2 at 80 %.)"""
    v = rep[metric]
    a = not (v["mean"] - Z_RULE * v["sd"] <= 0 <= v["mean"] + Z_RULE * v["sd"])
    se = _jk_se(v)
    b = not (v["full"] - Z_RULE * se <= 0 <= v["full"] + Z_RULE * se)
    return a and b and (v["full"] > 0) == (v["mean"] > 0)


def table_model_comparison(r: dict, resamp: dict | None) -> str:
    """Differences between models in Q_NX(10), re-projection analysis."""
    if not resamp:
        return ""
    rep = {(p["a"], p["b"], p["algorithm"]): p for p in resamp["pairs"]}
    algs = [a for a in ALGOS if any(k[2] == a for k in rep)]
    pairs = []
    for k in rep:
        if k[:2] not in pairs:
            pairs.append(k[:2])

    def cell(a, b, g):
        p = rep.get((a, b, g))
        if not p:
            return "--"
        v = p["Q_NX"]
        k = round(v["share_positive"] * v["reps"])
        same = k if v["mean"] > 0 else v["reps"] - k
        mark = r"$^\ast$" if _ordered(p) else ""
        return f"${v['mean']:+.3f}${mark} {{\\tiny ({same})}}"
    rows = [[f"{MODELS[a]} $-$ {MODELS[b]}"] + [cell(a, b, g) for g in algs] for a, b in pairs]
    n = resamp["reps"]
    return table("modelcomp", "Differences Between Models in $Q_{NX}(10)$",
                 ["Pair"] + [ALGOS[g] for g in algs], rows,
                 f"Mean of the paired difference over {n} repetitions; each takes the same random "
                 f"{int(100 * resamp['fraction'])}\\% of the words for both models, projects them again with seed = "
                 f"repetition index and evaluates at $K = {resamp['K_subsample']}$ (the same fraction of the other "
                 f"words as $K = 10$ in the full sample). In brackets: repetitions, of {n}, with the sign of the mean. "
                 "$^\\ast$: an ordering stated in the text: the mean $\\pm 2.935$ SD and the difference on all "
                 f"{N} words $\\pm 2.935$ times its delete-$d$ jackknife SE \\cite{{r46}} both exclude zero, with the "
                 "same sign (Bonferroni over the 15 pairs of a configuration). Without a mark the two models are not "
                 "distinguished. Descriptive intervals, not tests. "
                 "The analysis with the layouts fixed is in Table~\\ref{tab:modelcomp-fixed}. " + provenance(resamp))


def table_model_comparison_fixed(r: dict) -> str:
    """Appendix: the word-sampling part alone (layouts fixed)."""
    mc = r.get("model_comparison")
    if not mc:
        return ""
    fixed = {(p["a"], p["b"], p["algorithm"]): p for p in mc["pairs"]}
    algs = [a for a in ALGOS if any(k[2] == a for k in fixed)]
    pairs = []
    for k in fixed:
        if k[:2] not in pairs:
            pairs.append(k[:2])

    def cell(a, b, g):
        p = fixed.get((a, b, g))
        if not p:
            return "--"
        v = p["Q_NX"]
        se = _jk_se(v)
        return f"${v['full']:+.3f}$" + ("" if v["full"] - Z_RULE * se <= 0 <= v["full"] + Z_RULE * se else r"$^\ast$")
    rows = [[f"{MODELS[a]} $-$ {MODELS[b]}"] + [cell(a, b, g) for g in algs] for a, b in pairs]
    return table("modelcomp-fixed", "Differences Between Models in $Q_{NX}(10)$ With the Layouts Fixed",
                 ["Pair"] + [ALGOS[g] for g in algs], rows,
                 f"Difference on all {N} words. {mc['reps']} random subsets of {int(100 * mc['fraction'])}\\% of the "
                 f"words with each layout fixed, evaluated at $K = {mc.get('K_subsample', '?')}$: the variation due "
                 "to the choice of words alone, without the projection's own variability. $^\\ast$: the difference "
                 "$\\pm 2.935$ times its delete-$d$ jackknife SE excludes zero. Not used for statements in the text "
                 "(see Table~\\ref{tab:modelcomp}). " + provenance(r))


# Okabe-Ito palette (colour-blind safe); every configuration also has its own
# line style and marker, so the curves stay apart in greyscale.
STYLE = {"pca": ("#0072B2", "-", "o"), "tsne": ("#D55E00", "--", "s"), "tsne_p30": ("#000000", ":", "^"),
         "umap": ("#009E73", "-.", "D"), "isomap": ("#CC79A7", (0, (5, 1, 1, 1)), "v")}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.4, "font.size": 10})
    return plt


def figure_curves(r: dict, sens: dict, name: str, caption: str) -> str:
    """R_NX(K) and B_NX(K) for K = 1..N-2 on a log scale, a column per model.
    Stochastic configurations show the seed range (min-max over the sensitivity
    seeds) as a band around the canonical seed; the grey band around B_NX = 0 is
    2 SD of i.i.d. random layouts at K = 10."""
    plt = _plt()
    keys6 = tuple(MODELS)
    groups = [("", keys6[:3]), ("", keys6[3:])]
    fig, axes = plt.subplots(4, 3, figsize=(10.0, 10.0), sharex=True, sharey="row")
    sband = {}
    for c in sens["configs"]:
        alg = "tsne_p30" if c["algorithm"] == "tsne" and c["overrides"].get("perplexity") == 30.0 else c["algorithm"]
        if c.get("curves_full"):
            sband[(c["model"], alg)] = c["curves_full"]
    for g, (gname, keys) in enumerate(groups):
        for j, mk in enumerate(keys):
            mname = MODELS[mk]
            for c in (c for c in r["configs"] if c["model"] == mk):
                col, ls, mkr = STYLE[c["algorithm"]]
                f = c["curves_full"]
                K = np.array(f["K"])
                every = sorted(set((np.geomspace(1, len(K), 10).astype(int) - 1).tolist()))  # even on log K
                for i, m in enumerate(("R_NX", "B_NX")):
                    ax = axes[2 * g + i, j]
                    ax.plot(K, f[m], color=col, linestyle=ls, linewidth=1.3, marker=mkr, markersize=3.5,
                            markevery=every, label=ALGO_PLAIN[c["algorithm"]])
                    b = sband.get((mk, c["algorithm"]))
                    if b:
                        ax.fill_between(K, b[m]["min"], b[m]["max"], color=col, alpha=0.18, linewidth=0)
            base = r.get("baselines", {}).get(mk)
            if base:
                sd = base["iid"]["B_NX"]["sd"]
                axes[2 * g + 1, j].axhspan(-2 * sd, 2 * sd, color="#999999", alpha=0.25, linewidth=0)
            axes[2 * g + 1, j].axhline(0, color="#444444", linewidth=0.7)
            axes[2 * g, j].set_title(mname, fontsize=10.5, fontweight="bold")
            for i in range(2):
                axes[2 * g + i, j].set_xscale("log")
                axes[2 * g + i, j].axvline(K_MAIN, color="#444444", linewidth=0.6, linestyle=":")
        axes[2 * g, 0].set_ylabel("$R_{NX}(K)$")
        axes[2 * g + 1, 0].set_ylabel("$B_{NX}(K)$")
    for j in range(3):
        axes[3, j].set_xlabel("$K$ (log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = ROOT / "docs" / "figures" / f"{name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return "\n".join([r"\begin{figure*}[tp]", r"\centering",
                      rf"\includegraphics[width=\dimexpr\textwidth-2\fboxrule\relax,frame]{{figures/{name}.png}}",
                      rf"\caption{{{caption}}}\label{{fig:{name.replace('_', '-')}}}", r"\end{figure*}"])


def _sens_rows(s: dict):
    label = {(a, json.dumps(o, sort_keys=True)): n for a, o, n in [
        ("tsne", {"perplexity": 5.0}, "t-SNE $p=5$"), ("tsne", {"perplexity": 30.0}, "t-SNE $p=30$"), ("umap", {}, "UMAP")]}
    for c in s["configs"]:
        yield MODELS[c["model"]], label[(c["algorithm"], json.dumps(c["overrides"], sort_keys=True))], c


def table_sensitivity(s: dict) -> str:
    """Two tables, so that every column of mean +- SD fits the text width:
    co-ranking measures first, then the structure measures."""
    pm = lambda v, signed=False: num(v["mean"], signed) + r"$\pm$" + num(v["sd"])
    rng = lambda v: f"$[{v['min']:+.3f}, {v['max']:+.3f}]$"
    rows_a, rows_b = [], []
    for model, conf, c in _sens_rows(s):
        m, q = at_k(c["curves"], K_MAIN), c["quality"]
        d = next(d for d in q["density"] if d["K"] == K_MAIN)
        rows_a.append([model, conf, pm(m["trustworthiness"]), pm(m["continuity"]), pm(m["Q_NX"]),
                       pm(m["B_NX"], True), rng(m["B_NX"]), pm(c["curves_full"]["AUC_lnK"])])
        rows_b.append([model, conf, pm(q["knn_purity"]), pm(q["separation_auc"]), pm(q["davies_bouldin"]),
                       pm(q["stress_sn"]), pm(q["distance_pearson"], True), pm(d["density_spearman"], True)])
    seeds = ", ".join(map(str, s["seeds"]))
    note = (rf"Mean $\pm$ sample standard deviation over seeds \{{{seeds}\}}. An ordering between two configurations "
            r"is stated in the text only when the seed ranges do not overlap. ")
    a = table("sensitivity", "Sensitivity of the Co-Ranking Measures to Seed and Perplexity at $K = 10$",
              ["Model", "Configuration", "$M_T$", "$M_C$", "$Q_{NX}$", "$B_{NX}$", "$B_{NX}$ [min, max]",
               r"AUC$_{\ln K}$"], rows_a, note + "Brackets: smallest and largest value over the seeds. " + provenance(s))
    b = table("sensitivity-structure", "Sensitivity of the Structure Measures to Seed and Perplexity at $K = 10$",
              ["Model", "Configuration", r"$h_{10}$", r"$A_{\mathrm{sep}}$", "$DB$", r"$\mathrm{SNS}$", "$r_D$",
               r"$\rho_{\mathrm{dens}}$"], rows_b, note + provenance(s))
    return a + "\n\n" + b


def table_ablation(main: dict, abl: dict) -> str:
    pca = {c["model"]: at_k(c["curves"], K_MAIN) for c in main["configs"] if c["algorithm"] == "pca"}
    rows = []
    for c in abl["configs"]:
        a, m = pca[c["model"]], at_k(c["curves"], K_MAIN)
        rows.append([MODELS[c["model"]], f"{num(a['trustworthiness'])} / {num(a['continuity'])}",
                     f"{num(m['trustworthiness'])} / {num(m['continuity'])}", num(m["B_NX"], True)])
    return table("ablation", "PCA With and Without Centring",
                 ["Model", "PCA $M_T$ / $M_C$", "PCA-NC $M_T$ / $M_C$", "PCA-NC $B_{NX}$"], rows, provenance(abl))


# Tokenizer of each checkpoint (its tokenizer.json / model card).
TOKENIZER = {"gpt2": "byte-level BPE", "qwen": "byte-level BPE", "gemma": "SentencePiece",
             "olmo": "byte-level BPE (GPT-NeoX-derived)", "smollm2": "byte-level BPE", "bloom": "byte-level BPE (multilingual)"}


def table_models(r: dict, ds: dict) -> str:
    rows = []
    for mk in MODELS:
        if mk not in r["original_space"]:
            continue
        cf = r["original_space"][mk].get("config") or {}
        rows.append([MODELS[mk], r"\path|" + ds["models"][mk]["hf_id"] + "|", LABS[mk], TOKENIZER[mk],
                     f"{cf.get('hidden_size', '?'):,}" if cf.get("hidden_size") else "?",
                     f"{cf['vocab_size']:,}" if cf.get("vocab_size") else "?",
                     "yes" if cf.get("tie_word_embeddings") else "no" if cf else "?"])
    return table("model-checkpoints", r"Model Checkpoints (Width, Rows and Tying From Each \texttt{config.json})",
                 ["Model", "Repository", "Lab", "Tokenizer", "$d$", "Matrix rows", "Tied"], rows,
                 r"Revisions (commit hashes) are recorded in \texttt{data/dataset.json}. Tied: "
                 "the input matrix is "
                 "shared with the output layer (the language-modelling head), so the rows studied are also output "
                 "word vectors.")


def table_dataset(ds: dict, dsb: dict | None = None) -> str:
    """Construction of the exploratory (PTB) and, if present, the confirmatory (Brown) sample."""
    def col(d):
        c = d["counts"]
        per = c["single_token_per_category"]
        cats = [k for k in ("content_noun", "content_verb", "function_word") if k in per]
        return [f"{c.get('ptb_tokens', c.get('corpus_tokens')):,}",
                f"{c['lexical_types']:,}",
                str(len(c["excluded_artefacts"])),
                f"{c['excluded_tie']} / {c['excluded_outside_partition']:,}",
                (f"{d['excluded_words']}" if "excluded_words" in d else "--"),
                f"{c['after_disambiguation']:,}",
                (lambda xs: r"\shortstack[l]{" + ", ".join(xs[:3]) + r"\\" + ", ".join(xs[3:]) + "}")(
                    [f"{MODELS[k].split()[0]} {v:,}" for k, v in c["dropped_multi_token"].items()]),
                " / ".join(f"{per[k]:,}" for k in cats) + " (" + " / ".join(
                    {"content_noun": "n", "content_verb": "v", "function_word": "f"}[k] for k in cats) + ")",
                rf"\textbf{{{d['N']}}} ({d['N'] // len(cats)} per category)"]
    stages = ["Corpus tokens", "Lexical types (lower-cased, alphabetic, no proper nouns)",
              "Excluded artefacts (clitic stems, name-internal forms)",
              "Excluded: category tie / majority outside the partition",
              "Words of the exploratory sample, left out wherever they occur", "Remaining after the exclusions",
              "Dropped as multi-token (first failing tokenizer)",
              f"Single-token in all {len(ds['models'])} tokenizers, per category",
              r"\textbf{Balanced sample $N$}"]
    cols = [col(ds)] + ([col(dsb)] if dsb else [])
    rows = [[st, *(cc[i] for cc in cols)] for i, st in enumerate(stages)]
    head = ["Stage", "Exploratory (PTB, NLTK sample)"] + (["Confirmatory (Brown)"] if dsb else [])
    note = f"Dataset hashes: exploratory {tt(ds['dataset_hash'][:12])}" + (
        f", confirmatory {tt(dsb['dataset_hash'][:12])} (nouns and verbs only, built after "
        f"\\texttt{{docs/PROTOCOL.md}} was committed)." if dsb else ".")
    return table("dataset", "Construction of the Two Lexical Samples", head, rows, note)


CLAIMS = [("C1_trustworthiness", r"C1: $M_T(10)$, neighbourhood configuration above PCA"),
          ("C1_continuity", r"C1: $M_C(10)$, neighbourhood configuration above PCA"),
          ("C1", r"\quad C1, both measures"),
          ("C2_rho_D", r"C2: $\rho_D$, PCA above the neighbourhood configuration"),
          ("C2_R_NX_Kg", r"C2: $R_{NX}(\lfloor N/4 \rfloor)$, PCA above the neighbourhood configuration"),
          ("C2", r"\quad C2, both measures"),
          ("C3", r"C3: no configuration best on all five measures (models)")]


def table_confirmatory(ev_x: dict, ev_c: dict | None) -> str:
    """Claims C1 to C3 of docs/PROTOCOL.md on both samples."""
    cell = lambda ev, k: (f"{ev['outcomes'][k]['met']} of {ev['outcomes'][k]['of']}, {ev['outcomes'][k]['outcome']}"
                          if ev else "--")
    rows = [[label, cell(ev_x, k), cell(ev_c, k)] for k, label in CLAIMS]
    return table("confirmatory", "The Hypothesis of the Research Proposal, Tested as Claims C1 to C3",
                 ["Claim (criterion of the protocol)", "Exploratory sample (PTB)", "Confirmatory sample (Brown)"], rows,
                 "Cells meeting the criterion out of all cells (6 models $\\times$ 3 neighbourhood configurations: "
                 "t-SNE at perplexity 5 and 30, UMAP); C3 counts models. Above PCA: the minimum over five seeds exceeds "
                 "PCA's value; PCA above: PCA's value exceeds the maximum over five seeds. Supported: every cell; partly "
                 "supported: at least half. Criteria fixed in \\texttt{docs/PROTOCOL.md} before the confirmatory sample "
                 "was built; the exploratory sample had been analysed before. C3 uses the canonical seed. Evaluated by "
                 "\\texttt{docs/confirmatory.py} from \\texttt{results/main\\_<hash>.json} and "
                 "\\texttt{results/sensitivity\\_<hash>.json} of both samples (hashes \\texttt{37ad3d560734}, "
                 "\\texttt{cd8ff9c81179}).")


def _jk_factor(resamp: dict) -> float:
    """Delete-d jackknife factor sqrt(n / (N - n)), n words per subsample of N:
    the same factor as ``ensy.experiment.paired_interval``."""
    n = int(round(resamp["fraction"] * N))
    return (n / (N - n)) ** 0.5


def table_contrasts(resamp: dict, ev: dict, name: str, sample: str) -> str:
    """Word-sampling uncertainty of the cells of C1 and C2: the paired difference
    configuration minus PCA over the re-projections (``contrasts_vs_pca``), full-
    sample difference +- 1.96 jackknife SE; a cell is resolved when the interval
    excludes zero on the side of the criterion."""
    fac = _jk_factor(resamp)
    con = {(c["model"], c["algorithm"]): c for c in resamp["contrasts_vs_pca"]}
    measures = (("C1_trustworthiness", "trustworthiness", +1, r"C1, $M_T(10)$"),
                ("C1_continuity", "continuity", +1, r"C1, $M_C(10)$"),
                ("C2_rho_D", "rho_D", -1, r"C2, $\rho_D$"),
                ("C2_R_NX_Kg", "R_NX_Kg", -1, r"C2, $R_{NX}(\lfloor N/4 \rfloor)$"))
    rows = []
    for key, m, sign, label in measures:
        met = res_met = res_not = 0
        within = []
        for cell in ev["cells"][key]:
            c = con[(cell["model"], cell["config"])][m]
            half = 1.96 * fac * c["sd"]
            lo, hi = c["full"] - half, c["full"] + half
            resolved_for = (lo > 0) if sign > 0 else (hi < 0)
            resolved_against = (hi < 0) if sign > 0 else (lo > 0)
            met += cell["ok"]
            res_met += cell["ok"] and resolved_for
            res_not += (not cell["ok"]) and resolved_against
            if not (resolved_for or resolved_against):
                within.append(f"{MODELS[cell['model']].split()[0]} {ALGOS[cell['config']].replace('t-SNE ($p=', 'p').replace('$)', '')}")
        n = len(ev["cells"][key])
        rows.append([label, f"{met} of {n}", f"{res_met}", f"{res_not}",
                     ", ".join(within) if within else "none"])
    return table(name, "Word-Sampling Uncertainty of the Cells of C1 and C2" + (f" ({sample})" if sample else ""),
                 ["Measure", "Cells met", "Met, resolved", "Not met, resolved", "Within the word-sampling error"],
                 rows,
                 r"Paired difference configuration minus PCA at the canonical seed, full-sample value $\pm 1.96$ "
                 "delete-$d$ jackknife standard errors over the re-projected subsamples (measures at the scaled $K$ and "
                 r"$\lfloor n/4 \rfloor$ inside a subsample). Resolved: the interval excludes zero on the side of the "
                 "criterion (met) or on the other side (not met). The criterion itself uses the seed range, so a cell "
                 "can be met while its interval at the canonical seed includes zero. p5, p30: t-SNE at perplexity 5, 30. "
                 + provenance(resamp),
                 spec="llll>{\\raggedright\\arraybackslash}p{0.5\\textwidth}")


def table_intervals(resamp: dict, name: str = "intervals", sample: str = "") -> str:
    """95% intervals per configuration from the full-pipeline re-projections:
    full-sample value +- 1.96 delete-d jackknife SE (SD x sqrt(n/(N-n)))."""
    f = resamp["fraction"]
    factor = _jk_factor(resamp)
    rows = []
    for c in resamp["per_config"]:
        cells = []
        for m, signed in (("trustworthiness", False), ("Q_NX", False), ("B_NX", True)):
            v = c[m]
            half = 1.96 * factor * v["sd"]
            cells.append(f"{num(v['full'], signed)} [{num(v['full'] - half, signed)}, {num(v['full'] + half, signed)}]")
        rows.append([MODELS[c["model"]], ALGOS[c["algorithm"]], *cells])
    return table(name, "95\\,\\% Intervals of the Main Measures at $K = 10$" + (f" ({sample})" if sample else ""),
                 ["Model", "Algorithm", "$M_T$", "$Q_{NX}$", "$B_{NX}$"], rows,
                 f"Full-sample value [interval]: value $\\pm 1.96$ delete-$d$ jackknife standard errors, from "
                 f"{resamp['reps']} subsamples of {int(round(100 * f))}\\,\\% of the words, each projected again "
                 f"(stochastic configurations with a new seed), so the interval covers the words and the projection "
                 f"together. The subsample values use the scaled neighbourhood size $K = {resamp['K_subsample']}$. "
                 + provenance(resamp))


def table_two_d_seeds(sens: dict) -> str:
    """2-D layouts over the five seeds (stochastic configurations)."""
    rows = []
    rng_ = lambda v, signed=False: f"{num(v['min'], signed)} to {num(v['max'], signed)}"
    for (m, a), c in _sens_index(sens).items():
        t = c.get("two_d")
        if not t:
            continue
        rows.append([MODELS[m], ALGOS[a], rng_(t["trustworthiness"]), rng_(t["Q_NX"]), rng_(t["B_NX"], True),
                     rng_(t["AUC_lnK"]), rng_(t["knn_purity"])])
    return table("twod-seeds", "Two-Dimensional Layouts over Five Seeds ($K = 10$)",
                 ["Model", "Algorithm", "$M_T$", "$Q_{NX}$", "$B_{NX}$", r"AUC$_{\ln K}$", r"$h_{10}$"], rows,
                 "Range (minimum to maximum) over the seeds of the sensitivity analysis; every 2-D "
                 "layout is a separate run with n\\_components = 2. " + provenance(sens))


def replace_region(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(% BEGIN:{name}\n).*?(% END:{name})", re.DOTALL)
    if not pat.search(text):
        raise SystemExit(f"marker {name} not found in DOCS.tex")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hash", default=None, help="dataset hash prefix (default: from data/dataset.json)")
    args = ap.parse_args()
    ds = json.loads((ROOT / "data" / "dataset.json").read_text(encoding="utf-8"))
    global N
    N = ds["N"]
    h = args.hash or ds["dataset_hash"][:12]
    main_r, abl, sens, rob = load("main", h), load("ablation", h), load("sensitivity", h), load("robustness", h)
    res_path = ROOT / "results" / f"resampling_{h}.json"
    resamp = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
    text = DOCS.read_text(encoding="utf-8").replace("\r\n", "\n")
    for name, body in {
        "dataset": table_dataset(ds, json.loads((ROOT / "data" / "dataset_brown.json").read_text(encoding="utf-8"))
                                 if (ROOT / "data" / "dataset_brown.json").exists() else None),
        "models": table_models(main_r, ds),
        "main": table_main(main_r),
        "highdim": table_highdim(main_r),
        "category": table_category(main_r),
        "scope": table_scope(main_r),
        "baselines": table_baselines(main_r),
        "robustness": table_robustness(rob, main_r, sens),
        "twod": table_two_d(main_r),
        "unambiguous": table_unambiguous(main_r),
        "lexical": table_lexical(main_r),
        "modelcomp": table_model_comparison(main_r, resamp),
        "modelcomp-fixed": table_model_comparison_fixed(main_r),
        "curves": figure_curves(main_r, sens, "curves_rnx_bnx",
                                r"Exploratory sample. Quality $R_{NX}(K)$ (rows 1 and 3) and behaviour $B_{NX}(K)$ (rows 2 "
                                r"and 4) for $K = 1$ to $N-2$, on a log scale, three models per pair of rows. Bands: "
                                r"range over five seeds for t-SNE and UMAP, in the colour of the line (black for "
                                r"t-SNE at perplexity 30, so its band looks grey). Horizontal grey band centred on "
                                r"$B_{NX} = 0$: $\pm 2$ SD of $B_{NX}(10)$ for i.i.d. random layouts. Dotted line: "
                                r"$K = 10$. Positive $B_{NX}$: intrusive; negative: extrusive. The fall of every "
                                r"$R_{NX}$ curve near $K = N-2$ is discussed in Section~\ref{sec:neighbourhood-preservation}."),
        "sensitivity": table_sensitivity(sens),
        "ablation": table_ablation(main_r, abl),
    }.items():
        text = replace_region(text, name, body)
    # intervals, 2-D seeds and the confirmatory round (docs/PROTOCOL.md)
    import importlib.util
    spec = importlib.util.spec_from_file_location("confirmatory", ROOT / "docs" / "confirmatory.py")
    CF = importlib.util.module_from_spec(spec); spec.loader.exec_module(CF)
    ev_x = CF.evaluate(h, ROOT / "results")
    blocks = {"intervals": table_intervals(resamp, "intervals", "exploratory sample") if resamp else None,
              "twod-seeds": table_two_d_seeds(sens) if any("two_d" in c for c in sens["configs"]) else None}
    bpath = ROOT / "data" / "dataset_brown.json"
    ev_c = None
    if bpath.exists():
        dsb = json.loads(bpath.read_text(encoding="utf-8"))
        hb = dsb["dataset_hash"][:12]
        if (ROOT / "results" / f"main_{hb}.json").exists():
            ev_c = CF.evaluate(hb, ROOT / "results")
            mb = load("main", hb)
            blocks["main-brown"] = table_main(mb, "main-brown", "Co-Ranking Metrics at $K = 10$ on the Confirmatory "
                                                                "Sample (Brown, Content Words)")
            rb_path = ROOT / "results" / f"resampling_{hb}.json"
            if rb_path.exists():
                rb = json.loads(rb_path.read_text(encoding="utf-8"))
                blocks["intervals-brown"] = table_intervals(rb, "intervals-brown", "confirmatory sample")
                if "contrasts_vs_pca" in rb:
                    blocks["contrasts-brown"] = table_contrasts(rb, ev_c, "contrasts-brown", "confirmatory sample")
    if resamp and "contrasts_vs_pca" in resamp:
        blocks["contrasts"] = table_contrasts(resamp, ev_x, "contrasts", "exploratory sample")
    blocks["confirmatory"] = table_confirmatory(ev_x, ev_c)
    for name, body in blocks.items():
        if body and f"% BEGIN:{name}\n" in text:
            text = replace_region(text, name, body)
    DOCS.write_text(text, encoding="utf-8", newline="\n")
    print(f"DOCS.tex updated from results *_{h}.json")


if __name__ == "__main__":
    main()
