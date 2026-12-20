# -*- coding: utf-8 -*-
r"""
build_tables_v6_part5.py  --  tables and tests of exp13_mondrian_confirm.py (AURA v6, part 5)
============================================================================================
Reads <results_dir>/mondrian_confirm_per_run.csv and writes
  tables_v6_part5.tex          booktabs tables P5a (mean +- std over runs), P5b (per-partition means),
                               P5c (one-sided Wilcoxon tests, Holm over datasets)
  summary_v6_part5.txt         plain-text summary (validity, gains, tests, split-42 question, bridge)
  numbers_v6_part5.json        every number of the summary, machine readable

Pre-specified comparisons (alpha = --alpha, default 0.05; comparator reference = --ref, default AB,
i.e. the baseline gets all of V_cal = A u B, twice the reference rows of AURA's final step):
  H1  AURA-Stouffer C_mondrian_auraK  >  LUNAR C_mondrian_auraK   (same categories)
  H2  AURA-Stouffer C_mondrian_auraK  >  LUNAR C_pooled
  secondary: > LUNAR C_mondrian_ownK, > KNN C_mondrian_auraK, > KNN C_pooled, and the Mondrian gain
  of AURA (Mondrian - pooled) > the Mondrian gain of LUNAR (difference in differences);
  "AURA Mondrian > AURA pooled" on all partitions and on the four partitions other than split 42.
Each test is a one-sided Wilcoxon signed-rank test of the paired differences (i) over runs
(partition x model seed; runs of one partition share the split, so they are not independent) and
(ii) over partition means (n = 5 at most; smallest attainable one-sided p = 1/32 = 0.031). Holm's
correction is applied over the datasets, separately for every comparison and level.

Usage
  python build_tables_v6_part5.py --results_dir ~/runs/aura_v6
  python build_tables_v6_part5.py --results_dir ~/runs/aura_v6 --alpha 0.01 --suffix _a01
  python build_tables_v6_part5.py --results_dir ~/runs/aura_v6 --exp11_csv ~/runs/aura_v6/model_variants_per_seed.csv
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DATASETS = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIoT2023-v2", "CICIDS2017"]
PAIR = ["setting", "split_seed", "seed"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--csv", default="mondrian_confirm_per_run.csv,mondrian_confirm_per_run_cicids.csv",
                   help="comma list of result files in --results_dir (those that exist are concatenated)")
    p.add_argument("--fit_scope", default="train")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--ref", default="AB", choices=["AB", "B"], help="reference set of the baselines' conformal rules")
    p.add_argument("--exp11_csv", default=None, help="exp11 model_variants_per_seed.csv for the bridge check (fit_scope all, split 42)")
    p.add_argument("--suffix", default="")
    return p.parse_args()


# ----------------------------------------------------------------------------
def config_name(method, rule, ref):
    return f"{method}|{rule}|{ref}"


def configs(alpha, ref, methods_present):
    """(label, method, rule, ref) in table order."""
    out = [("AURA-Stouffer pooled", "AURA-Stouffer", "C_pooled", "B"),
           ("AURA-Stouffer Mondrian (AURA K)", "AURA-Stouffer", "C_mondrian_auraK", "B"),
           ("AURA-Stouffer Mondrian (own K)", "AURA-Stouffer", "C_mondrian_ownK", "B"),
           ("AURA-Fisher pooled", "AURA-Fisher", "C_pooled", "B"),
           ("AURA-Fisher Mondrian (AURA K)", "AURA-Fisher", "C_mondrian_auraK", "B")]
    for b in ("LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT", "DIF"):
        if b in methods_present:
            out += [(f"{b} pooled", b, "C_pooled", ref),
                    (f"{b} Mondrian (AURA K)", b, "C_mondrian_auraK", ref),
                    (f"{b} Mondrian (own K)", b, "C_mondrian_ownK", ref)]
    return out


def select(df, method, rule, ref, alpha):
    d = df[(df.method == method) & (df.rule == rule) & (df.ref == ref)]
    if rule != "S":
        d = d[np.isclose(d.alpha, alpha)]
    return d


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(ok), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def wilcoxon_greater(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, 0
    if np.all(d == 0):
        return 1.0, len(d)
    try:
        return float(wilcoxon(d, alternative="greater").pvalue), len(d)
    except ValueError:
        return np.nan, len(d)


def paired(df, a, b, alpha, value="macro_f1"):
    """Paired run-level differences a - b (configs as (method, rule, ref))."""
    x = select(df, *a, alpha)[PAIR + [value]].rename(columns={value: "a"})
    y = select(df, *b, alpha)[PAIR + [value]].rename(columns={value: "b"})
    return x.merge(y, on=PAIR)


def fmt(x, nd=3):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


# ----------------------------------------------------------------------------
def main():
    a = parse_args()
    paths = [os.path.join(a.results_dir, c.strip()) for c in a.csv.split(",") if c.strip()]
    paths = [p_ for p_ in paths if os.path.exists(p_) and os.path.getsize(p_) > 0]
    if not paths:
        raise SystemExit(f"none of {a.csv} found in {a.results_dir}")
    path = ", ".join(paths)
    df0 = pd.concat([pd.read_csv(p_) for p_ in paths], ignore_index=True)
    lines, nums = [], {"alpha": a.alpha, "ref": a.ref, "fit_scope": a.fit_scope, "source": path}

    def say(s=""):
        lines.append(s)
        print(s)

    df = df0[df0.fit_scope == a.fit_scope].copy()
    if df.empty:
        raise SystemExit(f"no rows with fit_scope={a.fit_scope} in {path}")
    sets = [d for d in DATASETS if d in set(df.setting)] + sorted(set(df.setting) - set(DATASETS))
    methods = set(df.method)
    cfgs = configs(a.alpha, a.ref, methods)
    atag = f"C{int(round(a.alpha * 100)):02d}"
    say(f"AURA v6 part 5 (exp13): Mondrian calibration on new partitions, fit_scope={a.fit_scope}, alpha={a.alpha}, "
        f"baseline reference={a.ref}")
    say(f"source: {path}")
    for s in sets:
        d = df[(df.setting == s) & (df.unit == "AURA")]
        say(f"  {s}: {d[['split_seed', 'seed']].drop_duplicates().shape[0]} AURA runs, partitions "
            f"{sorted(d.split_seed.unique().tolist())}, quick={int(d.quick.max()) if len(d) else '-'}")

    # ---------------- validity
    say("\n1. VALIDITY: realised benign FPR of every conformal rule (mean over runs; max over runs)")
    val = {}
    for s in sets:
        d = df[(df.setting == s) & (df.rule != "S")]
        for al in sorted(d.alpha.dropna().unique()):
            e = d[np.isclose(d.alpha, al)]
            g = e.groupby(["method", "rule", "ref"]).benign_fpr.agg(["mean", "max"])
            val[f"{s}|{al:g}"] = {"mean_min": float(g["mean"].min()), "mean_max": float(g["mean"].max()),
                                  "run_max": float(g["max"].max())}
            say(f"  {s:12s} alpha={al:<5g} mean FPR over rules in [{g['mean'].min():.4f}, {g['mean'].max():.4f}], "
                f"largest single-run FPR {g['max'].max():.4f}; mean cat_fpr_max: "
                + ", ".join(f"{k[0]}:{k[1].replace('C_', '')}:{k[2]} {v:.3f}" for k, v in
                            e[e.method.isin(['AURA-Stouffer', 'LUNAR'])].groupby(['method', 'rule', 'ref']).cat_fpr_max.mean().items()))
    nums["validity"] = val

    # ---------------- table A: mean +- std over runs
    say(f"\n2. MACRO-F1 at alpha={a.alpha} (mean +- std over runs; realised FPR in brackets)")
    tabA = {}
    for lab, mth, rule, ref in cfgs:
        tabA[lab] = {}
        for s in sets:
            d = select(df[df.setting == s], mth, rule, ref, a.alpha)
            if len(d):
                tabA[lab][s] = {"mean": float(d.macro_f1.mean()), "std": float(d.macro_f1.std(ddof=1)) if len(d) > 1 else np.nan,
                                "fpr": float(d.benign_fpr.mean()), "cat_fpr_max": float(d.cat_fpr_max.mean()), "n": int(len(d))}
        say(f"  {lab:34s} " + " | ".join(
            f"{s}: {fmt(v['mean'])}+-{fmt(v['std'])} [{fmt(v['fpr'])}]" for s, v in tabA[lab].items()))
    nums["table_runs"] = tabA

    # ---------------- table B: per-partition means
    key_cfgs = [("AURA-Stouffer pooled", "AURA-Stouffer", "C_pooled", "B"),
                ("AURA-Stouffer Mondrian", "AURA-Stouffer", "C_mondrian_auraK", "B"),
                ("LUNAR pooled", "LUNAR", "C_pooled", a.ref),
                ("LUNAR Mondrian (AURA K)", "LUNAR", "C_mondrian_auraK", a.ref),
                ("LUNAR Mondrian (own K)", "LUNAR", "C_mondrian_ownK", a.ref)]
    key_cfgs = [c for c in key_cfgs if c[1] in methods]
    say(f"\n3. PER-PARTITION MEANS of Macro-F1 at alpha={a.alpha} (mean over model seeds)")
    tabB = {}
    for s in sets:
        tabB[s] = {}
        for lab, mth, rule, ref in key_cfgs:
            d = select(df[df.setting == s], mth, rule, ref, a.alpha)
            tabB[s][lab] = {int(k): float(v) for k, v in d.groupby("split_seed").macro_f1.mean().items()}
        splits = sorted(set().union(*[set(v) for v in tabB[s].values()])) if tabB[s] else []
        say(f"  {s}")
        say("    " + "split".ljust(8) + "".join(lab[:24].rjust(26) for lab, *_ in key_cfgs) + "   AURA Mondrian gain")
        for sp in splits:
            vals = [tabB[s][lab].get(sp, np.nan) for lab, *_ in key_cfgs]
            gain = tabB[s].get("AURA-Stouffer Mondrian", {}).get(sp, np.nan) - tabB[s].get("AURA-Stouffer pooled", {}).get(sp, np.nan)
            say("    " + str(sp).ljust(8) + "".join(fmt(v).rjust(26) for v in vals) + f"   {gain:+.3f}")
    nums["table_partitions"] = tabB

    # ---------------- tests
    A_mon = ("AURA-Stouffer", "C_mondrian_auraK", "B")
    A_pool = ("AURA-Stouffer", "C_pooled", "B")
    tests = [("H1", "AURA Mondrian > LUNAR Mondrian (AURA K)", A_mon, ("LUNAR", "C_mondrian_auraK", a.ref)),
             ("H2", "AURA Mondrian > LUNAR pooled", A_mon, ("LUNAR", "C_pooled", a.ref)),
             ("S1", "AURA Mondrian > LUNAR Mondrian (own K)", A_mon, ("LUNAR", "C_mondrian_ownK", a.ref)),
             ("S2", "AURA Mondrian > KNN Mondrian (AURA K)", A_mon, ("KNN", "C_mondrian_auraK", a.ref)),
             ("S3", "AURA Mondrian > KNN pooled", A_mon, ("KNN", "C_pooled", a.ref)),
             ("S4", "AURA Mondrian > AURA pooled (all splits)", A_mon, A_pool),
             ("S5", "AURA Mondrian > AURA pooled (splits != 42)", A_mon, A_pool)]
    say(f"\n4. ONE-SIDED WILCOXON TESTS on Macro-F1 at alpha={a.alpha} (Holm over datasets; runs / partition means)")
    res = {}
    for tid, label, A, B in tests:
        if A[0] not in methods or B[0] not in methods:
            continue
        rows = []
        for s in sets:
            pr = paired(df[df.setting == s], A, B, a.alpha)
            if tid == "S5":
                pr = pr[pr.split_seed != 42]
            dr = (pr.a - pr.b).to_numpy()
            pm = pr.groupby("split_seed")[["a", "b"]].mean()
            dp = (pm.a - pm.b).to_numpy()
            p_r, n_r = wilcoxon_greater(dr)
            p_p, n_p = wilcoxon_greater(dp)
            rows.append({"setting": s, "mean_diff": float(np.mean(dr)) if len(dr) else np.nan,
                         "n_pos_runs": int((dr > 0).sum()), "n_runs": n_r, "p_runs": p_r,
                         "n_pos_parts": int((dp > 0).sum()), "n_parts": n_p, "p_parts": p_p})
        hr = holm([r["p_runs"] for r in rows])
        hp = holm([r["p_parts"] for r in rows])
        for r, x, y in zip(rows, hr, hp):
            r["p_runs_holm"], r["p_parts_holm"] = float(x), float(y)
        res[tid] = {"label": label, "a": "|".join(A), "b": "|".join(B), "rows": rows}
        say(f"  {tid} {label}   [{'|'.join(A)}  vs  {'|'.join(B)}]")
        for r in rows:
            say(f"     {r['setting']:12s} diff {fmt(r['mean_diff'])}  runs {r['n_pos_runs']}/{r['n_runs']} > 0, "
                f"p={fmt_p(r['p_runs'])} (Holm {fmt_p(r['p_runs_holm'])})  |  partitions {r['n_pos_parts']}/{r['n_parts']} > 0, "
                f"p={fmt_p(r['p_parts'])} (Holm {fmt_p(r['p_parts_holm'])})")
    # difference in differences: does Mondrian help AURA more than it helps LUNAR?
    if "LUNAR" in methods:
        say(f"\n  DiD  Mondrian gain of AURA-Stouffer minus Mondrian gain of LUNAR (AURA K, ref {a.ref}), one-sided > 0")
        did_rows = []
        for s in sets:
            g1 = paired(df[df.setting == s], A_mon, A_pool, a.alpha).assign(gA=lambda t: t.a - t.b)[PAIR + ["gA"]]
            g2 = paired(df[df.setting == s], ("LUNAR", "C_mondrian_auraK", a.ref), ("LUNAR", "C_pooled", a.ref),
                        a.alpha).assign(gL=lambda t: t.a - t.b)[PAIR + ["gL"]]
            g = g1.merge(g2, on=PAIR)
            dd = (g.gA - g.gL).to_numpy()
            pm = g.groupby("split_seed")[["gA", "gL"]].mean()
            p_r, n_r = wilcoxon_greater(dd)
            p_p, n_p = wilcoxon_greater((pm.gA - pm.gL).to_numpy())
            did_rows.append({"setting": s, "gain_aura": float(g.gA.mean()) if len(g) else np.nan,
                             "gain_lunar": float(g.gL.mean()) if len(g) else np.nan, "p_runs": p_r, "n_runs": n_r,
                             "p_parts": p_p, "n_parts": n_p})
        for r, x, y in zip(did_rows, holm([r["p_runs"] for r in did_rows]), holm([r["p_parts"] for r in did_rows])):
            r["p_runs_holm"], r["p_parts_holm"] = float(x), float(y)
            say(f"     {r['setting']:12s} gain AURA {r['gain_aura']:+.3f}, gain LUNAR {r['gain_lunar']:+.3f}; "
                f"p runs={fmt_p(r['p_runs'])} (Holm {fmt_p(r['p_runs_holm'])}), p partitions={fmt_p(r['p_parts'])} "
                f"(Holm {fmt_p(r['p_parts_holm'])})")
        res["DiD"] = {"label": "Mondrian gain AURA > Mondrian gain LUNAR", "rows": did_rows}
    nums["tests"] = res

    # ---------------- split 42 vs the others
    say("\n5. IS SPLIT 42 SPECIAL? AURA-Stouffer Mondrian gain (Mondrian - pooled), mean over seeds")
    s42 = {}
    for s in sets:
        pr = paired(df[df.setting == s], A_mon, A_pool, a.alpha)
        if not len(pr):
            continue
        g = (pr.assign(g=pr.a - pr.b).groupby("split_seed").g.mean())
        other = g[g.index != 42]
        s42[s] = {"gain_split42": float(g.get(42, np.nan)), "gain_other_mean": float(other.mean()) if len(other) else np.nan,
                  "gain_other_min": float(other.min()) if len(other) else np.nan,
                  "gain_other_max": float(other.max()) if len(other) else np.nan}
        say(f"  {s:12s} split 42: {fmt(s42[s]['gain_split42'])}; other partitions: mean {fmt(s42[s]['gain_other_mean'])} "
            f"(range {fmt(s42[s]['gain_other_min'])} to {fmt(s42[s]['gain_other_max'])})")
    nums["split42"] = s42

    # ---------------- bridge to exp11
    if a.exp11_csv and os.path.exists(a.exp11_csv):
        say("\n6. BRIDGE to exp11 (fit_scope=all, split 42): exp13 AURA rows vs model_variants_per_seed.csv")
        x = pd.read_csv(a.exp11_csv)
        b = df0[(df0.fit_scope == "all") & (df0.split_seed == 42) & (df0.unit == "AURA") & (df0.categories != "ownK")]
        mets = ["macro_f1", "recall", "precision", "roc_auc", "pr_auc", "benign_fpr", "alarm_rate", "w_r", "w_c", "w_d", "w_x"]
        mm = b.merge(x[["setting", "seed", "variant"] + mets], on=["setting", "seed", "variant"], suffixes=("", "_x11"))
        if len(mm):
            diff = max(float((mm[k] - mm[k + "_x11"]).abs().max()) for k in mets)
            say(f"  {len(mm)} rows matched ({mm[['setting', 'seed']].drop_duplicates().shape[0]} runs); max|diff| over "
                f"{len(mets)} columns = {diff:.2e}" + ("  (identical)" if diff == 0 else
                                                     "  (GPU non-determinism or other settings if > 1e-6)"))
            for v in (f"V3_smooth_stouffer_{atag}", f"V3_mondrian_stouffer_{atag}"):
                e = mm[mm.variant == v]
                if len(e):
                    say(f"    {v}: exp13 {e.macro_f1.mean():.4f} vs exp11 {e.macro_f1_x11.mean():.4f} "
                        f"(settings {sorted(map(str, e.setting.unique()))}, seeds {sorted(int(v) for v in e.seed.unique())})")
            nums["bridge"] = {"rows": int(len(mm)), "max_abs_diff": diff}
        else:
            say("  no exp13 rows with fit_scope=all and split 42 match the exp11 file (run the bridge step first)")

    # ---------------- LaTeX
    tex = latex(a, sets, cfgs, tabA, key_cfgs, tabB, res)
    out_tex = os.path.join(a.results_dir, f"tables_v6_part5{a.suffix}.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex)
    with open(os.path.join(a.results_dir, f"summary_v6_part5{a.suffix}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.results_dir, f"numbers_v6_part5{a.suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(nums, f, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
    print(f"\nwrote {out_tex}, summary_v6_part5{a.suffix}.txt, numbers_v6_part5{a.suffix}.json")


def latex(a, sets, cfgs, tabA, key_cfgs, tabB, res):
    al = f"{a.alpha:g}"
    L = []
    L.append("% generated by build_tables_v6_part5.py -- needs \\usepackage{booktabs}")
    # P5a
    L.append("\\begin{table*}[t]\\centering\\small")
    L.append(f"\\caption{{Macro-F1 under the conformal false-alarm bound $\\alpha={al}$ on five partitions $\\times$ two seeds "
             f"(train-only preprocessing): mean $\\pm$ std over runs, realised benign FPR in brackets. Pooled = one "
             f"smoothed split-conformal reference; Mondrian = per-category references (AURA K: AURA's latent K-means "
             f"clusters; own K: K-means on the raw benign training features with the same K). AURA's final reference "
             f"is $B$; the baselines use {'$A\\cup B$' if a.ref == 'AB' else '$B$'}.}}")
    L.append("\\label{tab:p5_mondrian_runs}")
    L.append("\\begin{tabular}{l" + "c" * len(sets) + "}\\toprule")
    L.append("Method / final calibration & " + " & ".join(tex_escape(s) for s in sets) + " \\\\ \\midrule")
    prev = None
    for lab, mth, *_ in cfgs:
        if lab not in tabA or not tabA[lab]:
            continue
        grp = mth.split("-")[0]
        if prev is not None and grp != prev:
            L.append("\\midrule")
        prev = grp
        cells = []
        for s in sets:
            v = tabA[lab].get(s)
            cells.append("--" if v is None else f"{v['mean']:.3f}$\\pm${fmt(v['std'])} [{v['fpr']:.3f}]")
        L.append(tex_escape(lab) + " & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table*}\n")
    # P5b
    L.append("\\begin{table*}[t]\\centering\\small")
    L.append(f"\\caption{{Per-partition mean Macro-F1 at $\\alpha={al}$ (mean over two model seeds). Split 42 is the "
             f"partition used during model development.}}")
    L.append("\\label{tab:p5_mondrian_partitions}")
    L.append("\\begin{tabular}{ll" + "c" * len(key_cfgs) + "}\\toprule")
    L.append("Dataset & Split & " + " & ".join(tex_escape(c[0]) for c in key_cfgs) + " \\\\ \\midrule")
    for i, s in enumerate(sets):
        splits = sorted(set().union(*[set(v) for v in tabB[s].values()])) if tabB.get(s) else []
        for j, sp in enumerate(splits):
            cells = [fmt(tabB[s].get(c[0], {}).get(sp, np.nan)) for c in key_cfgs]
            L.append((tex_escape(s) if j == 0 else "") + f" & {sp} & " + " & ".join(cells) + " \\\\")
        if i < len(sets) - 1:
            L.append("\\midrule")
    L.append("\\bottomrule\\end{tabular}\\end{table*}\n")
    # P5c
    L.append("\\begin{table}[t]\\centering\\small")
    L.append(f"\\caption{{One-sided Wilcoxon signed-rank tests on Macro-F1 at $\\alpha={al}$: mean paired difference, "
             f"Holm-adjusted $p$ over the datasets, over runs ($n\\le10$) and over partition means ($n\\le5$, smallest "
             f"attainable $p=0.031$).}}")
    L.append("\\label{tab:p5_mondrian_tests}")
    L.append("\\begin{tabular}{llccc}\\toprule")
    L.append("Comparison & Dataset & $\\Delta$F1 & $p_{\\text{runs}}$ & $p_{\\text{part}}$ \\\\ \\midrule")
    first = True
    for tid in ("H1", "H2", "S1", "S2", "S4", "S5", "DiD"):
        if tid not in res:
            continue
        if not first:
            L.append("\\midrule")
        first = False
        for j, r in enumerate(res[tid]["rows"]):
            dlt = r.get("mean_diff", r.get("gain_aura", np.nan) - r.get("gain_lunar", np.nan) if tid == "DiD" else np.nan)
            name = f"{tid}: {res[tid]['label']}" if j == 0 else ""
            L.append(f"{tex_escape(name)} & {tex_escape(r['setting'])} & {dlt:+.3f} & {fmt_p(r['p_runs_holm'])} & "
                     f"{fmt_p(r['p_parts_holm'])} \\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
