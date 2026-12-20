r"""
build_tables_v6_model.py
========================
LaTeX (booktabs) tables M1 to M4 from the outputs of exp11_model_variants.py.

  M1   fusion rules under the bound (alpha = 0.05): Macro-F1 per dataset and mean, with one-sided
       exact Wilcoxon tests "learned Fisher > rule" (Holm over the datasets of one rule); M1b gives
       recall and benign FPR; a block of simplified models (three evidences, best single) follows.
  M2   AURA (label-assisted selection) against AURA-U (surrogate, attack-label-free selection),
       S and C rules.
  M3   smoothed against release p-values: realised FPR spread per seed, zero-alarm seeds, number of
       distinct p_T values, Macro-F1.
  M4   day-ordered CICIDS2017: AURA-C (release), smoothed, re-calibrated, Mondrian, ACI.

Usage
  python build_tables_v6_model.py --results_dir results_v2/aura_v6
  python build_tables_v6_model.py --results_dir results_v2/aura_v6 --rule stouffer      (tables for the Stouffer model)
Outputs  <results_dir>/tables_v6_model<tag>.tex, m1_tests<tag>.csv, m2_tests<tag>.csv
"""
import os
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DATASETS = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
FUSE = [("V3_fuse_minp", "Minimum $p$ (four evidences)"),
        ("V3_fuse_minp_dx", "Minimum $p$ (two detectors)"),
        ("V3_fuse_minp_learned", "Weighted minimum $p$, learned"),
        ("V3_fuse_cauchy", "Cauchy (ACAT), equal"),
        ("V3_fuse_cauchy_learned", "Cauchy, learned"),
        ("V3_fuse_stouffer", "Stouffer, equal"),
        ("V3_fuse_stouffer_learned", "Stouffer, learned"),
        ("V3_fuse_fisher_eq", "Fisher, equal"),
        ("V3_fuse_fisher_learned", "Fisher, learned (AURA)")]
SIMPLER = [("V3_wo_r", "Without reconstruction, learned Fisher"),
           ("V3_wo_r_stouffer", "Without reconstruction, learned Stouffer"),
           ("V3_best_single", "Best single evidence"),
           ("V3_det_clipped", "Release AURA-C (clipped, unsmoothed)")]
REF = "V3_fuse_fisher_learned"


def wil(x, y, alternative):
    """Exact Wilcoxon signed-rank on paired seeds, zero differences dropped; 1.0 if all equal."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    try:
        return float(wilcoxon(d[d != 0], alternative=alternative, mode="exact").pvalue)
    except TypeError:
        return float(wilcoxon(d[d != 0], alternative=alternative, method="exact").pvalue)
    except ValueError:
        return 1.0


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.where(np.isfinite(ps))[0]
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        out[j] = run
    return out


def ms(v, nd=3):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "--"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1):.{nd}f}"


def mean_only(v, nd=3):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return f"{v.mean():.{nd}f}" if len(v) else "--"


def per_seed(df, setting, variant, metric, test="test"):
    g = df[(df.setting == setting) & (df.variant == variant) & (df.test == test)]
    return g.set_index("seed")[metric].sort_index()


def paired(df, setting, va, vb, metric, test="test"):
    a, b = per_seed(df, setting, va, metric, test), per_seed(df, setting, vb, metric, test)
    idx = a.index.intersection(b.index)
    return a.loc[idx].values, b.loc[idx].values, list(idx)


def table(caption, label, colspec, header, body, note=None):
    s = ["\\begin{table*}[!t]", "\\centering\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\textwidth}{!}{%", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
         header + "\\\\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}}"]
    if note:
        s.append(f"\\par\\smallskip\\parbox{{\\textwidth}}{{\\scriptsize {note}}}")
    s.append("\\end{table*}")
    return "\n".join(s)


# ----------------------------------------------------------------------------
def m1(df, alpha_tag, ds):
    tests = []
    for stem, _ in FUSE + SIMPLER:
        if stem == REF:
            continue
        ps = []
        for d in ds:
            x, y, _ = paired(df, d, f"{REF}_{alpha_tag}", f"{stem}_{alpha_tag}", "macro_f1")
            p1 = wil(x, y, "greater") if len(x) else np.nan
            p2 = wil(x, y, "two-sided") if len(x) else np.nan
            ps.append(p1)
            tests.append({"rule": stem, "dataset": d, "n_seeds": len(x), "mean_ref": np.mean(x) if len(x) else np.nan,
                          "mean_rule": np.mean(y) if len(y) else np.nan, "diff": np.mean(np.asarray(x) - np.asarray(y)) if len(x) else np.nan,
                          "wins": int(np.sum(np.asarray(x) > np.asarray(y))), "ties": int(np.sum(np.asarray(x) == np.asarray(y))),
                          "losses": int(np.sum(np.asarray(x) < np.asarray(y))), "p_one_sided_ref_better": p1, "p_two_sided": p2})
        h = holm(ps)
        h2 = holm([t["p_two_sided"] for t in tests[-len(ds):]])
        for t, hv, hv2 in zip(tests[-len(ds):], h, h2):
            t["p_holm_one_sided"] = hv
            t["p_holm_two_sided"] = hv2
    T = pd.DataFrame(tests)

    def mark(stem, d):
        if stem == REF or not len(T):
            return ""
        r = T[(T.rule == stem) & (T.dataset == d)]
        if not len(r):
            return ""
        r = r.iloc[0]
        if r.p_holm_one_sided < 0.05:
            return "$^{\\dagger}$"
        if r.p_holm_two_sided < 0.05 and r["diff"] < 0:
            return "$^{\\ast}$"
        return ""

    body = []
    for block in (FUSE, SIMPLER):
        for stem, name in block:
            cells, means = [], []
            for d in ds:
                v = per_seed(df, d, f"{stem}_{alpha_tag}", "macro_f1").values
                cells.append(ms(v) + mark(stem, d))
                if len(v):
                    means.append(np.mean(v))
            name_ = f"\\textbf{{{name}}}" if stem == REF else name
            body.append(f"{name_} & " + " & ".join(cells) + f" & {np.mean(means):.3f}" if len(means) == len(ds)
                        else f"{name_} & " + " & ".join(cells) + " & --")
            body[-1] += "\\\\"
        if block is FUSE:
            body.append("\\midrule")
    a = float(alpha_tag[1:]) / 100
    t1 = table(f"Fusion rules under the bound ($\\alpha={a:.2f}$): Macro-F1 of the C rule, mean $\\pm$ standard deviation over seeds. "
               "All rules use the same smoothed component $p$-values of the unclipped evidences and are calibrated again on $B$. "
               "$^{\\dagger}$: learned Fisher is better (one-sided exact Wilcoxon over seeds, Holm over the datasets, $p<0.05$); "
               "$^{\\ast}$: the rule is better than learned Fisher (two-sided, Holm, $p<0.05$).",
               "tab:fusion_rules", "l" + "c" * (len(ds) + 1), "Fusion rule & " + " & ".join(ds) + " & Mean", body)
    body2 = []
    for block in (FUSE, SIMPLER):
        for stem, name in block:
            cells = []
            for d in ds:
                cells.append(mean_only(per_seed(df, d, f"{stem}_{alpha_tag}", "recall").values) + " / " +
                             mean_only(per_seed(df, d, f"{stem}_{alpha_tag}", "benign_fpr").values))
            body2.append(f"{name} & " + " & ".join(cells) + "\\\\")
        if block is FUSE:
            body2.append("\\midrule")
    t2 = table(f"Recall / benign FPR of the fusion rules at $\\alpha={a:.2f}$ (means over seeds).", "tab:fusion_rules_rf",
               "l" + "c" * len(ds), "Fusion rule & " + " & ".join(ds), body2)
    return t1 + "\n\n" + t2, T


def m2(df, rule, ds, alpha_tag="C05"):
    sfx = "" if rule == "fisher" else "_" + rule
    A, U = "V3_smooth" + sfx, "V3_U" + sfx
    body, tests = [], []
    for d in ds:
        cells = []
        for v in (f"{A}_S", f"{U}_S", f"{A}_{alpha_tag}", f"{U}_{alpha_tag}"):
            cells.append(ms(per_seed(df, d, v, "macro_f1").values))
        for v in (f"{A}_{alpha_tag}", f"{U}_{alpha_tag}"):
            cells.append(mean_only(per_seed(df, d, v, "benign_fpr").values))
        x, y, idx = paired(df, d, f"{A}_{alpha_tag}", f"{U}_{alpha_tag}", "macro_f1")
        xs, ys, _ = paired(df, d, f"{A}_S", f"{U}_S", "macro_f1")
        p = wil(x, y, "two-sided") if len(x) else np.nan
        ps = wil(xs, ys, "two-sided") if len(xs) else np.nan
        g = df[(df.setting == d) & (df.variant == f"{U}_{alpha_tag}")]
        same = int(g.same_selection_as_labelled.fillna(0).sum()) if len(g) else 0
        cells += [f"{ps:.3f}" if np.isfinite(ps) else "--", f"{p:.3f}" if np.isfinite(p) else "--", f"{same}/{len(g)}"]
        body.append(f"{d} & " + " & ".join(cells) + "\\\\")
        tests.append({"dataset": d, "rule": rule, "p_two_sided_S": ps, "p_two_sided_C": p, "same_selection": same, "n": len(g),
                      "mean_A_C": np.mean(x) if len(x) else np.nan, "mean_U_C": np.mean(y) if len(y) else np.nan})
    a = float(alpha_tag[1:]) / 100
    t = table("AURA with label-assisted selection against AURA-U, whose detectors, orientations, cluster count and weights are chosen "
              "on surrogate anomalies built from benign flows only. Macro-F1 mean $\\pm$ standard deviation; FPR is the mean benign "
              f"false-alarm rate of the C rule at $\\alpha={a:.2f}$; $p$ is the two-sided exact Wilcoxon test over seeds; the last column "
              "counts the seeds in which AURA-U chose the same detectors and $K$. The S rule of both uses the labelled validation "
              "threshold and isolates the effect of the selection; the C rule of AURA-U uses no attack label at any step.",
              "tab:aura_u", "lccccccccc",
              "Dataset & S: AURA & S: AURA-U & C: AURA & C: AURA-U & FPR AURA & FPR AURA-U & $p$ (S) & $p$ (C) & Same", body)
    return t, pd.DataFrame(tests)


def m3(df, ds):
    body = []
    versions = [("V3_det_clipped", "release (clipped, ties count)"), ("V3_det_unclipped", "unclipped, ties count"),
                ("V3_smooth", "unclipped, smoothed")]
    for d in ds:
        first = True
        for stem, name in versions:
            f05 = per_seed(df, d, f"{stem}_C05", "benign_fpr").values
            f01 = per_seed(df, d, f"{stem}_C01", "benign_fpr").values
            zero = int(np.sum(per_seed(df, d, f"{stem}_C05", "alarm_rate").values == 0))
            nu = per_seed(df, d, f"{stem}_C05", "n_unique_pT").values
            nt = per_seed(df, d, f"{stem}_C05", "n_test").values
            rng05 = f"[{np.min(f05):.3f}, {np.max(f05):.3f}]" if len(f05) else "--"
            cells = [ms(f05), rng05, ms(f01), f"{zero}/{len(f05)}",
                     (f"{np.mean(nu):,.0f} / {np.mean(nt):,.0f}".replace(",", "{,}") if len(nu) else "--"),
                     ms(per_seed(df, d, f"{stem}_C05", "macro_f1").values), ms(per_seed(df, d, f"{stem}_C01", "macro_f1").values)]
            body.append(f"{d if first else ''} & {name} & " + " & ".join(cells) + "\\\\")
            first = False
        body.append("\\midrule")
    if body and body[-1] == "\\midrule":
        body.pop()
    return table("Release against smoothed conformal $p$-values. FPR at $\\alpha=0.05$: mean $\\pm$ standard deviation and "
                 "[minimum, maximum] over seeds; zero-alarm seeds are seeds whose C rule raised no alarm on the test window; "
                 "distinct $p_T$ counts the distinct final $p$-values among the test flows.",
                 "tab:smoothed", "llccccccc",
                 "Dataset & $p$-values & FPR (0.05) & Range (0.05) & FPR (0.01) & Zero-alarm seeds & Distinct $p_T$ / flows "
                 "& Macro-F1 (0.05) & Macro-F1 (0.01)", body)


def m4(dt, rule="fisher"):
    sfx = "" if rule == "fisher" else "_" + rule
    rows = [("REL_V2_conf_C05", "AURA-C, release ($p$-values with ties)", "none"),
            (f"V3_smooth{sfx}_C05", "AURA-C, smoothed", "none"),
            ("REL_V2_conf_C05_recal_unlabelled", "Re-calibrated on Thursday, release", "none"),
            (f"V3_recal{sfx}_C05", "Re-calibrated on Thursday, smoothed", "none"),
            (f"V3_mondrian{sfx}_C05", "Mondrian (per latent cluster)", "none"),
            (f"V3_aci_phi01{sfx}_C05", "ACI, audit $\\phi=0.01$", "phi"),
            (f"V3_aci_phi05{sfx}_C05", "ACI, audit $\\phi=0.05$", "phi")]
    s = "CICIDS2017-temporal"
    body = []
    for v, name, lab in rows:
        cells = []
        for day in ("thursday", "friday"):
            g = dt[(dt.setting == s) & (dt.variant == v) & (dt.test == day)]
            cells += [ms(g.benign_fpr.values), ms(g.macro_f1.values)]
        g = dt[(dt.setting == s) & (dt.variant == v)]
        if lab == "phi" and len(g):
            labels = f"{g.groupby('seed').n_audited.first().mean():,.0f}".replace(",", "{,}")
        else:
            labels = "0"
        body.append(f"{name} & " + " & ".join(cells) + f" & {labels}\\\\")
    return table("Day-ordered CICIDS2017 (fitted on Monday and Tuesday, calibrated on Wednesday) at $\\alpha=0.05$: benign FPR and "
                 "Macro-F1 on Thursday and Friday, mean $\\pm$ standard deviation over seeds. Re-calibrated rules are evaluated on Friday "
                 "only. Verified labels counts the flows whose label the analyst reveals to ACI (a uniform random audit of the "
                 "Thursday and Friday stream); every other rule uses no label after Wednesday.",
                 "tab:temporal_v6", "lccccc",
                 "Rule & FPR Thu. & Macro-F1 Thu. & FPR Fri. & Macro-F1 Fri. & Verified labels", body)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results_v2/aura_v6")
    p.add_argument("--tag", default="")
    p.add_argument("--temporal_tag", default=None, help="tag of the temporal file if different")
    p.add_argument("--rule", default="fisher", choices=["fisher", "stouffer"], help="main learned rule for M2 and M4")
    p.add_argument("--alpha_tag", default="C05", help="alpha of M1 (C05, C01, C10)")
    a = p.parse_args()
    fs = os.path.join(a.results_dir, f"model_variants_per_seed{a.tag}.csv")
    ttag = a.tag if a.temporal_tag is None else a.temporal_tag
    ft = os.path.join(a.results_dir, f"temporal_variants_per_seed{ttag}.csv")
    out = [f"% generated by build_tables_v6_model.py from {os.path.basename(fs)} and {os.path.basename(ft)}",
           "% requires \\usepackage{booktabs,graphicx}"]
    if os.path.exists(fs):
        df = pd.read_csv(fs)
        ds = [d for d in DATASETS if d in set(df.setting)]
        print(f"[tables] standard file: datasets {ds}, seeds per dataset "
              f"{df.groupby('setting').seed.nunique().to_dict()}")
        if ds:
            t1, T1 = m1(df, a.alpha_tag, ds)
            out += ["% ---- M1", t1]
            T1.to_csv(os.path.join(a.results_dir, f"m1_tests{a.tag}.csv"), index=False)
            t2, T2 = m2(df, a.rule, ds)
            out += ["% ---- M2", t2]
            T2.to_csv(os.path.join(a.results_dir, f"m2_tests{a.tag}.csv"), index=False)
            out += ["% ---- M3", m3(df, ds)]
            with pd.option_context("display.width", 200):
                print(T1[["rule", "dataset", "n_seeds", "diff", "wins", "ties", "losses", "p_one_sided_ref_better",
                          "p_holm_one_sided", "p_two_sided"]].round(4).to_string())
    else:
        print(f"[tables] {fs} not found: M1-M3 skipped")
    if os.path.exists(ft):
        dt = pd.read_csv(ft)
        out += ["% ---- M4", m4(dt, a.rule)]
    else:
        print(f"[tables] {ft} not found: M4 skipped")
    path = os.path.join(a.results_dir, f"tables_v6_model{a.tag}.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(out) + "\n")
    print(f"[tables] written {path}")


if __name__ == "__main__":
    main()
