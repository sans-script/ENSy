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

MODELS = {"gpt2": "GPT-2", "qwen": "Qwen 2.5 0.5B", "gemma2": "Gemma 2 2B", "bert": "BERT base", "roberta": "RoBERTa base", "modernbert": "ModernBERT base"}
DECODERS, ENCODERS = ("gpt2", "qwen", "gemma2"), ("bert", "roberta", "modernbert")
ALGOS = {"pca": "PCA", "tsne": "t-SNE ($p=5$)", "tsne_p30": "t-SNE ($p=30$)", "umap": "UMAP", "isomap": "Isomap"}
ALGO_PLAIN = {"pca": "PCA", "tsne": "t-SNE p=5", "tsne_p30": "t-SNE p=30", "umap": "UMAP", "isomap": "Isomap"}
K_MAIN = 10


def num(v: float, signed: bool = False, d: int = 3) -> str:
    if signed:
        return f"${'-' if v < 0 else '+'}{abs(v):.{d}f}$"
    return f"{v:.{d}f}"


def tt(text: str) -> str:
    """Monospace text with LaTeX special characters escaped."""
    return r"\texttt{" + re.sub(r"([_%&#$])", r"\\\1", text) + "}"


def load(kind: str, h: str) -> dict:
    return json.loads((ROOT / "results" / f"{kind}_{h}.json").read_text(encoding="utf-8"))


def at_k(curves, k):
    return next(c for c in curves if c["K"] == k)


def provenance(r: dict) -> str:
    env = r["environment"]
    clean = "clean" if env["working_tree_dirty"] is False else "modified"
    return (f"Source: {tt('results/' + r['kind'] + '_' + r['dataset_hash'][:12] + '.json')}, commit "
            f"{tt((env['commit_sha'] or '?')[:8])} ({clean} working tree), Python {env['python']}, "
            f"scikit-learn {env['scikit_learn']}, umap-learn {env['umap_learn']}, seed {r['seed']}, "
            f"extraction: {r['extraction']}"
            + (f", {env['processor']}, OpenBLAS kernels "
               f"{'/'.join(sorted({t['architecture'] for t in env['threadpools'] if t.get('architecture')}))}"
               if env.get("threadpools") else "") + ".")


def table(name: str, caption: str, header: list[str], rows: list[list[str]], note: str | None = None) -> str:
    """A full-width booktabs table float, caption above (IEEE), note below the rules."""
    spec = "l" * len(header)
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


def table_main(r: dict) -> str:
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
        note = (f"Random layouts (Table~\\ref{{tab:baselines}}): i.i.d.\\ points give $M_T \\approx {iid['trustworthiness']:.2f}$, "
                f"$Q_{{NX}} \\approx {iid['Q_NX']:.3f}$, $R_{{NX}} \\approx {iid['R_NX']:.3f}$, AUC $\\approx {iid['AUC_lnK']:.3f}$ "
                f"and $B_{{NX}}$ within $\\pm {2 * bsd:.3f}$ (2 SD); a random linear projection gives $B_{{NX}}$ from "
                f"${min(lin):+.3f}$ to ${max(lin):+.3f}$. "
                "$\\sigma_\\epsilon$: SD of $B_{NX}(10)$ when the reference vectors receive noise of norm 0.01 "
                "and the layout is kept. ")
    return table("main", "Co-Ranking Metrics at $K = 10$ and Area Under $R_{NX}(K)$ for Every Model and Projection",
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
                 "i.i.d.: 438 Gaussian points in $\\mathbb{R}^3$, unrelated to the data; random linear: projection of the "
                 "vectors on a random orthonormal 3-D basis. $K=10$.")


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
                 r"(concentration); Hubs: skewness of the 10-occurrence / largest 10-occurrence (RADOVANOVI\'C et al.); "
                 r"$\Delta$10-NN: share of the 10 nearest neighbours that change when the mean vector is removed; $h_{10}$: "
                 r"10-NN category purity (chance $1/3$); $A_{\mathrm{sep}}$: rank separation of the categories (chance 0.5); "
                 r"$s$: Silhouette; PCA var.: variance of the three leading components; Tied: input matrix shared with "
                 r"the output layer (\texttt{config.json}).")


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


def table_robustness(rob: dict, main: dict) -> str:
    canon = {(c["model"], c["algorithm"]): c for c in main["configs"]}
    var = {(c["model"], c["algorithm"], c["variant"]): c for c in rob["configs"]}
    rows = []
    cell = lambda m: f"{num(m['Q_NX'])} / {num(m['B_NX'], True)}"
    for (mk, alg), c in canon.items():
        if alg == "pca":
            continue
        row = [MODELS[mk], ALGOS[alg], cell(at_k(c["curves"], K_MAIN)),
               cell(c["centred_reference"]) if c.get("centred_reference") else "--"]
        for v in ("centred", "euclidean", "exact"):
            x = var.get((mk, alg, v))
            row.append(cell(at_k(x["curves"], K_MAIN)) if x else "--")
        rows.append(row)
    return table("robustness", r"Robustness of $Q_{NX}(10)$ / $B_{NX}(10)$ to Preprocessing and Algorithmic Choices",
                 ["Model", "Algorithm", "Canonical", "Centred ref., same layout", "Centred, re-projected",
                  "Euclidean metric", "Exact t-SNE"], rows,
                 "Centred: mean vector removed, then renormalised (cosine is not invariant to translation). "
                 "Euclidean: Euclidean instead of cosine inside t-SNE, UMAP and Isomap (scikit-learn's t-SNE squares "
                 "non-Euclidean distances). Exact: t-SNE with the exact gradient instead of Barnes-Hut. " + provenance(rob))


def table_model_comparison(r: dict) -> str:
    mc = r.get("model_comparison")
    if not mc:
        return ""
    algs = [a for a in ALGOS if any(p["algorithm"] == a for p in mc["pairs"])]
    pairs = []
    for p in mc["pairs"]:
        if (p["a"], p["b"]) not in pairs:
            pairs.append((p["a"], p["b"]))
    idx = {(p["a"], p["b"], p["algorithm"]): p for p in mc["pairs"]}
    def cell(p, m):
        v = p[m]
        star = "" if v["lo"] <= 0 <= v["hi"] else r"$^\ast$"
        return f"${v['mean']:+.3f}${star}"
    rows = [[f"{MODELS[a]} $-$ {MODELS[b]}"] + [cell(idx[(a, b, g)], "Q_NX") if (a, b, g) in idx else "--" for g in algs]
            for a, b in pairs]
    return table("modelcomp", "Differences Between Models in $Q_{NX}(10)$ Under Paired Token Subsampling",
                 ["Pair"] + [ALGOS[g] for g in algs], rows,
                 f"Mean difference over {mc['reps']} random subsets of {int(100 * mc['fraction'])}\\% of the words, the same "
                 "subset for both models, ranks recomputed inside the subset. $^\\ast$: the 95\\% percentile interval "
                 "excludes zero; without the mark the two models are not distinguished. Trustworthiness intervals are in "
                 f"{tt('results/main_*.json')}.")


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
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 5.0), sharex=True, sharey="row")
    sband = {}
    for c in sens["configs"]:
        alg = "tsne_p30" if c["algorithm"] == "tsne" and c["overrides"].get("perplexity") == 30.0 else c["algorithm"]
        if c.get("curves_full"):
            sband[(c["model"], alg)] = c["curves_full"]
    for j, (mk, mname) in enumerate(MODELS.items()):
        for c in (c for c in r["configs"] if c["model"] == mk):
            col, ls, mkr = STYLE[c["algorithm"]]
            f = c["curves_full"]
            K = np.array(f["K"])
            every = sorted(set((np.geomspace(1, len(K), 10).astype(int) - 1).tolist()))  # even on log K
            for i, m in enumerate(("R_NX", "B_NX")):
                ax = axes[i, j]
                ax.plot(K, f[m], color=col, linestyle=ls, linewidth=1.3, marker=mkr, markersize=3.5,
                        markevery=every, label=ALGO_PLAIN[c["algorithm"]])
                b = sband.get((mk, c["algorithm"]))
                if b:
                    ax.fill_between(K, b[m]["min"], b[m]["max"], color=col, alpha=0.18, linewidth=0)
        base = r.get("baselines", {}).get(mk)
        if base:
            sd = base["iid"]["B_NX"]["sd"]
            axes[1, j].axhspan(-2 * sd, 2 * sd, color="#999999", alpha=0.25, linewidth=0)
        axes[1, j].axhline(0, color="#444444", linewidth=0.7)
        axes[0, j].set_title(mname, fontsize=11, fontweight="bold")
        axes[1, j].set_xlabel("$K$ (log scale)")
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].axvline(K_MAIN, color="#444444", linewidth=0.6, linestyle=":")
    axes[0, 0].set_ylabel("$R_{NX}(K)$")
    axes[1, 0].set_ylabel("$B_{NX}(K)$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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
               r"AUC$_{\ln K}$"], rows_a, note + "Brackets: smallest and largest value over the seeds.")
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
                 ["Model", "PCA $M_T$ / $M_C$", "PCA-NC $M_T$ / $M_C$", "PCA-NC $B_{NX}$"], rows)


def table_dataset(ds: dict) -> str:
    c = ds["counts"]
    drop = ", ".join(f"{MODELS[k]} {v}" for k, v in c["dropped_multi_token"].items())
    per = c["single_token_per_category"]
    rows = [["PTB tokens (NLTK sample)", f"{c['ptb_tokens']:,}"],
            ["Lexical types (lower-cased, alphabetic, no proper nouns)", f"{c['lexical_types']:,}"],
            ["Excluded artefacts (clitic stems, name-internal forms)", str(len(c["excluded_artefacts"]))],
            ["Excluded: category tie / majority outside the partition",
             f"{c['excluded_tie']} / {c['excluded_outside_partition']:,}"],
            ["After disambiguation", f"{c['after_disambiguation']:,}"],
            ["Dropped as multi-token (first failing tokenizer)", drop],
            ["Single-token in all four tokenizers: noun / verb / function",
             f"{per['content_noun']:,} / {per['content_verb']:,} / {per['function_word']}"],
            [r"\textbf{Balanced dataset $N$}", rf"\textbf{{{ds['N']}}} ({ds['N'] // 3} per category)"]]
    return table("dataset", "Construction of the Lexical Dataset", ["Stage", "Count"], rows,
                 f"Dataset hash {tt(ds['dataset_hash'][:12])}.")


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
    h = args.hash or ds["dataset_hash"][:12]
    main_r, abl, sens, rob = load("main", h), load("ablation", h), load("sensitivity", h), load("robustness", h)
    text = DOCS.read_text(encoding="utf-8").replace("\r\n", "\n")
    for name, body in {
        "dataset": table_dataset(ds),
        "main": table_main(main_r),
        "highdim": table_highdim(main_r),
        "category": table_category(main_r),
        "scope": table_scope(main_r),
        "baselines": table_baselines(main_r),
        "robustness": table_robustness(rob, main_r),
        "modelcomp": table_model_comparison(main_r),
        "curves": figure_curves(main_r, sens, "curves_rnx_bnx",
                                r"Quality $R_{NX}(K)$ (top) and behaviour $B_{NX}(K)$ (bottom) for $K = 1$ to $N-2$, on a "
                                r"log scale. Bands: range over five seeds for t-SNE and UMAP. Grey band: $\pm 2$ SD of "
                                r"$B_{NX}(10)$ for i.i.d. random layouts. Dotted line: $K = 10$. Positive $B_{NX}$: "
                                r"intrusive; negative: extrusive."),
        "sensitivity": table_sensitivity(sens),
        "ablation": table_ablation(main_r, abl),
    }.items():
        text = replace_region(text, name, body)
    DOCS.write_text(text, encoding="utf-8", newline="\n")
    print(f"DOCS.tex updated from results *_{h}.json")


if __name__ == "__main__":
    main()
