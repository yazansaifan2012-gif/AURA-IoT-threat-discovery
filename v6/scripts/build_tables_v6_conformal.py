r"""
build_tables_v6_conformal.py
============================
Tables for the v6 runs "every detector under the same conformal rule". Reads
    <v6>\conformal_baselines_per_seed*.csv      (exp8_conformal_baselines.py; every --tag is merged)
    <v6>\temporal_baselines_per_seed*.csv       (exp8_temporal_baselines.py)
    <v5>\standard_per_seed.csv, <v5>\temporal_per_seed.csv   (released AURA v5 results)
and writes to <out> (default <v6>\tables):
    tab_conformal_a05.tex        T1  Macro-F1 / recall / realised FPR at alpha = 0.05, wide (methods x datasets)
    tab_conformal_a05_long.tex   T1  the same stacked by dataset: mean+-std of all three, Wilcoxon p, reference size, ties
    tab_conformal_a01.tex        T2  alpha = 0.01, with the "unattainable" marks
    tab_conformal_a01_long.tex   T2  stacked
    tab_conformal_<aNN>*.tex     the same for every other alpha present in the CSV (0.10, 0.02)
    tab_rule_cost.tex            validation-threshold rule against the conformal rule, per detector
    tab_temporal_v6.tex          T3  day-ordered CICIDS2017 with LUNAR (and IForest / AE) added
    summary_v6_conformal.txt     the plain-text summary that is also printed
    numbers_v6_conformal.json    every number of the tables, for quoting in the text
Nothing is tuned here; the script aggregates and tests.

Statistics: mean and sample standard deviation over the seeds; one-sided paired Wilcoxon signed-rank
test over the seeds of one dataset (same test as paper\build_tables_v5.py). The reference of the tests
is AURA-C of the SAME run (--ref_method, default AURA = release pipeline); pairs are matched by seed.

Usage
    py build_tables_v6_conformal.py
    py build_tables_v6_conformal.py --v6 results_v2\aura_v6 --v5 results_v2\aura_v5 --out results_v2\aura_v6\tables
"""
import os
import sys
import glob
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DS_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
BASE_LABEL = {"LUNAR": "LUNAR", "AE": "AE", "IFOREST": "IForest", "ECOD": "ECOD", "ECOD_JOINT": "ECOD (joint scoring)",
              "KNN": "kNN distance", "DIF": "DIF", "DAGMM": "DAGMM", "DEEPSVDD": "DeepSVDD"}
BASE_ORDER = ["LUNAR", "AE", "IFOREST", "ECOD", "ECOD_JOINT", "KNN", "DAGMM", "DIF", "DEEPSVDD"]
KEYS = ["setting", "seed", "method", "rule", "ref", "alpha"]


def parse_args():
    p = argparse.ArgumentParser(description="LaTeX tables for the v6 conformal comparison")
    p.add_argument("--out_root", default="results_v2", help="v6 = <out_root>/aura_v6, v5 = <out_root>/aura_v5 (fallback results/aura_v5)")
    p.add_argument("--v6", default=None, help="folder with the exp8 outputs (default <out_root>/aura_v6)")
    p.add_argument("--v5", default=None, help="folder with standard_per_seed.csv / temporal_per_seed.csv (default results_v2\\aura_v5, else results\\aura_v5)")
    p.add_argument("--out", default=None, help="output folder (default <v6>\\tables)")
    p.add_argument("--ref_method", default="AURA", choices=["AURA", "AURA_unclipped"],
                   help="which AURA-C the Wilcoxon tests and the significance marks refer to")
    p.add_argument("--sig", type=float, default=0.05, help="significance level of the marks")
    a = p.parse_args()
    root = Path(a.out_root).expanduser()
    a.v6 = str(Path(a.v6).expanduser()) if a.v6 else str(root / "aura_v6")
    if a.v5 is None:
        cands = [root / "aura_v5", Path("results_v2") / "aura_v5", Path("results") / "aura_v5"]
        a.v5 = str(next((c for c in cands if (c / "standard_per_seed.csv").exists()), cands[0]))
    else:
        a.v5 = str(Path(a.v5).expanduser())
    a.out = str(Path(a.out).expanduser()) if a.out else str(Path(a.v6) / "tables")
    return a


# ----------------------------------------------------------------------------
def ms(x, d=3):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "--"
    return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def ms_txt(x, d=4):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "--"
    return f"{x.mean():.{d}f}+-{x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def paired_p(a, b):
    """One-sided paired Wilcoxon, H1: a > b (identical to paper/build_tables_v5.py). nan if < 2 pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(a) != len(b):
        return float("nan")
    d = a - b
    if np.all(d == 0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="greater").pvalue)
    except ValueError:
        return 1.0


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def atag(a):
    return f"a{int(round(float(a) * 100)):02d}"


def load_main(v6):
    files = [f for f in sorted(glob.glob(os.path.join(v6, "conformal_baselines_per_seed*.csv")))]
    if not files:
        return None, []
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True, sort=False)
    df = df[df["test"] == "test"].copy()
    df["ref"] = df["ref"].astype(str)
    df["alpha"] = df["alpha"].astype(float)
    df = df.drop_duplicates(subset=KEYS, keep="last").reset_index(drop=True)
    # synthetic methods: the release's best single evidence, scored as a plain one-stage detector
    add = []
    for suf in ("", "_unclipped"):
        bs = df[(df.method == "AURA_best_single" + suf)].drop_duplicates(["setting", "seed"])[["setting", "seed", "best_single"]]
        for _, r in bs.iterrows():
            if not isinstance(r["best_single"], str):
                continue
            g = df[(df.setting == r["setting"]) & (df.seed == r["seed"]) & (df.method == f"EV1_{r['best_single']}{suf}")].copy()
            g["method"] = "EV1_best" + suf
            add.append(g)
    if add:
        df = pd.concat([df] + add, ignore_index=True, sort=False)
    return df, files


class Cells:
    """(method, rule, ref, alpha) -> per-dataset frame sorted by seed."""

    def __init__(self, df):
        self.df = df

    def get(self, ds, method, rule, ref=None, alpha=None):
        g = self.df[(self.df.setting == ds) & (self.df.method == method) & (self.df.rule == rule)]
        if rule == "C":
            g = g[(g.ref == ref) & (np.abs(g.alpha - alpha) < 1e-9)]
        return g.sort_values("seed")

    def paired(self, ds, spec_a, spec_b, col="macro_f1"):
        a, b = self.get(ds, *spec_a), self.get(ds, *spec_b)
        m = a[["seed", col]].merge(b[["seed", col]], on="seed", suffixes=("_a", "_b"))
        return m[col + "_a"].values, m[col + "_b"].values


def row_specs(df, alpha):
    """Rows of T1/T2 in display order: (key, method, ref, label, in_wide_table)."""
    rows = [("aura", "AURA", "B", "AURA-C (fusion; release pipeline)", True),
            ("aura_u", "AURA_unclipped", "B", "AURA-C, evidences not clipped", True),
            ("bs", "AURA_best_single", "B", "Best single evidence, two-stage (release pipeline)", True),
            ("bs_u", "AURA_best_single_unclipped", "B", "Best single evidence, two-stage, not clipped", True),
            ("ev1_B", "EV1_best", "B", "Best single evidence as one detector, ref.\\ $B$ (clipped)", False),
            ("ev1u_B", "EV1_best_unclipped", "B", "Best single evidence as one detector, ref.\\ $B$", True),
            ("ev1u_AB", "EV1_best_unclipped", "AB", "Best single evidence as one detector, ref.\\ $A\\cup B$", True)]
    present = set(df.method.unique())
    for m in BASE_ORDER + sorted(present - set(BASE_ORDER)):
        if m in present and m in BASE_LABEL:
            rows.append((f"{m}_B", m, "B", f"{BASE_LABEL[m]}, ref.\\ $B$", True))
            rows.append((f"{m}_AB", m, "AB", f"{BASE_LABEL[m]}, ref.\\ $A\\cup B$", True))
    out = []
    for key, m, ref, lab, wide in rows:
        if len(df[(df.method == m) & (df.rule == "C") & (df.ref == ref) & (np.abs(df.alpha - alpha) < 1e-9)]):
            out.append((key, m, ref, lab, wide))
    return out


def cell_stats(C, ds, method, ref, alpha, ref_spec, sig):
    g = C.get(ds, method, "C", ref, alpha)
    if not len(g):
        return None
    st = {"n": int(len(g)), "f1": g.macro_f1.values, "rec": g.recall.values, "fpr": g.benign_fpr.values,
          "f1_mean": float(g.macro_f1.mean()), "rec_mean": float(g.recall.mean()), "fpr_mean": float(g.benign_fpr.mean()),
          "f1_std": float(g.macro_f1.std(ddof=1)) if len(g) > 1 else float("nan"),
          "rec_std": float(g.recall.std(ddof=1)) if len(g) > 1 else float("nan"),
          "fpr_std": float(g.benign_fpr.std(ddof=1)) if len(g) > 1 else float("nan"),
          "fpr_min": float(g.benign_fpr.min()), "fpr_max": float(g.benign_fpr.max()),
          "n_ref": float(g.n_ref.mean()), "ties": float(g.n_ties_at_max.mean()), "p_min_test": float(g.p_min_test.mean()),
          "unattainable": bool((1.0 / (g.n_ref + 1.0) > alpha).all()),
          "no_alarm_seeds": int((g.alarm_rate == 0).sum()),
          "tie_blocked_seeds": int(((g.p_min_test > alpha) & (1.0 / (g.n_ref + 1.0) <= alpha)).sum())}
    if (method, ref) != (ref_spec[0], ref_spec[2]):
        a, b = C.paired(ds, ref_spec + (alpha,), (method, "C", ref, alpha))
        st.update({"p_aura_gt": paired_p(a, b), "p_aura_lt": paired_p(b, a), "n_pairs": int(len(a)),
                   "delta": float(np.mean(a - b)) if len(a) else float("nan"), "wins": int(np.sum(a > b))})
    return st


def build_alpha_tables(C, df, datasets, alpha, args, NUM, lines):
    specs = row_specs(df, alpha)
    if not specs:
        return
    ref_spec = (args.ref_method, "C", "B")
    tag = atag(alpha)
    S = {(key, ds): cell_stats(C, ds, m, ref, alpha, ref_spec, args.sig) for key, m, ref, lab, wide in specs for ds in datasets}
    NUM[tag] = {key: {ds: {k: (v if not isinstance(v, np.ndarray) else [float(x) for x in v]) for k, v in S[(key, ds)].items()}
                      for ds in datasets if S[(key, ds)] is not None} for key, *_ in specs}
    n_seeds = {ds: max((S[(k, ds)]["n"] for k, *_ in specs if S[(k, ds)] is not None), default=0) for ds in datasets}
    ref_key = next((k for k, m, ref, *_ in specs if m == args.ref_method and ref == "B"), None)
    ref_lab = "AURA-C" if args.ref_method == "AURA" else "AURA-C (not clipped)"

    def best(ds, field, keys):
        vals = [S[(k, ds)][field] for k in keys if S[(k, ds)] is not None]
        return max(vals) if vals else float("nan")

    def marks(st):
        m = ""
        if st.get("p_aura_gt") is not None and not np.isnan(st.get("p_aura_gt", np.nan)):
            if st["p_aura_gt"] <= args.sig:
                m += "$^{\\dagger}$"
            elif st["p_aura_lt"] <= args.sig:
                m += "$^{\\ddagger}$"
        if st["unattainable"]:
            m += "$^{u}$"
        elif st["no_alarm_seeds"] > 0:
            m += "$^{\\circ}$"
        return m

    seeds_txt = ", ".join(f"{ds}: {n_seeds[ds]}" for ds in datasets)
    note = (f"$^{{\\dagger}}$: {ref_lab} is better than this row (one-sided paired Wilcoxon over the seeds, $p\\le{args.sig}$); "
            f"$^{{\\ddagger}}$: this row is better than {ref_lab} ($p\\le{args.sig}$). "
            f"$^{{u}}$: $\\alpha$ is unattainable because $1/(n_{{\\mathrm{{ref}}}}+1)>\\alpha$, so no alarm can be raised; "
            f"$^{{\\circ}}$: in at least one seed no alarm was raised because the smallest attainable $p$-value exceeded $\\alpha$ (ties at the reference maximum).")
    # ---------------- wide table
    wide = [s for s in specs if s[4]]
    wkeys = [s[0] for s in wide]
    with open(os.path.join(args.out, f"tab_conformal_{tag}.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
                f"\\caption{{Every detector under the same split-conformal alarm rule at $\\alpha={alpha:g}$ "
                f"(Macro-F1 as mean$\\pm$std over the seeds; recall and realised benign false-alarm rate (FPR) as means; seeds per dataset: {seeds_txt}). "
                "All rows share the split, the validation window and the benign calibration flows of AURA. Ref.\\ $B$ is the reference set of AURA's final step; "
                "ref.\\ $A\\cup B$ is every benign calibration flow AURA uses (the same label budget). Two-stage rows convert the score to a $p$-value against $A$ and calibrate again on $B$, as AURA does. "
                "Bold marks the best Macro-F1 and the best recall per dataset. " + note + "}\n"
                f"\\label{{tab:conformal_{tag}}}\n\\setlength{{\\tabcolsep}}{{3.5pt}}\n\\resizebox{{\\textwidth}}{{!}}{{%\n"
                "\\begin{tabular}{l" + "ccc" * len(datasets) + "}\n\\toprule\n")
        f.write("& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in datasets) + "\\\\\n"
                + " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(datasets))) + "\n")
        f.write("Detector and reference & " + " & ".join(["Macro-F1 & Recall & FPR"] * len(datasets)) + "\\\\\n\\midrule\n")
        first_base = next((i for i, s in enumerate(wide) if s[1] in BASE_LABEL), None)
        for i, (key, m, ref, lab, _) in enumerate(wide):
            if first_base is not None and i == first_base:
                f.write("\\midrule\n")
            cells = []
            for ds in datasets:
                st = S[(key, ds)]
                if st is None:
                    cells += ["--", "--", "--"]
                    continue
                f1 = ms(st["f1"])
                if st["f1_mean"] >= best(ds, "f1_mean", wkeys) - 0.0005:
                    f1 = "\\textbf{" + f1 + "}"
                rc = f"{st['rec_mean']:.3f}"
                if st["rec_mean"] >= best(ds, "rec_mean", wkeys) - 0.0005:
                    rc = "\\textbf{" + rc + "}"
                cells += [f1 + marks(st), rc, f"{st['fpr_mean']:.3f}"]
            f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    # ---------------- long table
    with open(os.path.join(args.out, f"tab_conformal_{tag}_long.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\scriptsize\n"
                f"\\caption{{Conformal alarm rule at $\\alpha={alpha:g}$, all detectors, per dataset (mean$\\pm$std over the seeds). "
                f"$\\Delta$ and $p$: mean Macro-F1 difference {ref_lab} minus the row and the one-sided paired Wilcoxon $p$-value that {ref_lab} is better "
                "($p_{\\mathrm{rev}}$: that the row is better). $n_{\\mathrm{ref}}$: size of the final reference set; ties: reference scores equal to the reference maximum; "
                "no alarm: seeds in which the rule raised no alarm.}\n"
                f"\\label{{tab:conformal_{tag}_long}}\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\resizebox{{\\textwidth}}{{!}}{{%\n"
                "\\begin{tabular}{llccccccccc}\n\\toprule\n"
                "Dataset & Detector and reference & Macro-F1 & Recall & FPR & $\\Delta$ & $p$ & $p_{\\mathrm{rev}}$ & $n_{\\mathrm{ref}}$ & ties & no alarm\\\\\n\\midrule\n")
        for di, ds in enumerate(datasets):
            keys = [s[0] for s in specs]
            for j, (key, m, ref, lab, _) in enumerate(specs):
                st = S[(key, ds)]
                if st is None:
                    continue
                f1 = ms(st["f1"])
                if st["f1_mean"] >= best(ds, "f1_mean", keys) - 0.0005:
                    f1 = "\\textbf{" + f1 + "}"
                dl = f"{st['delta']:+.3f}" if "delta" in st and not np.isnan(st["delta"]) else "--"
                f.write((ds if j == 0 else "") + f" & {lab} & {f1} & {ms(st['rec'])} & {ms(st['fpr'])} & {dl} & "
                        f"{fmt_p(st.get('p_aura_gt', np.nan))} & {fmt_p(st.get('p_aura_lt', np.nan))} & {st['n_ref']:.0f}"
                        + ("$^{u}$" if st["unattainable"] else "") + f" & {st['ties']:.1f} & {st['no_alarm_seeds']}/{st['n']}\\\\\n")
            if di < len(datasets) - 1:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    # ---------------- text
    lines.append("")
    lines.append("=" * 118)
    lines.append(f"CONFORMAL RULE AT alpha = {alpha:g}   (reference of the paired tests: {args.ref_method}, ref B)")
    lines.append("=" * 118)
    for ds in datasets:
        lines.append(f"\n{ds}   ({n_seeds[ds]} seeds)")
        lines.append(f"  {'detector / reference':52s} {'Macro-F1':>15s} {'recall':>15s} {'FPR':>15s} {'d(F1)':>7s} {'p(AURA>)':>9s} {'p(row>)':>8s} {'n_ref':>7s} {'ties':>5s} {'noAl':>5s}")
        for key, m, ref, lab, _ in specs:
            st = S[(key, ds)]
            if st is None:
                continue
            name = f"{m} [{ref}]"
            dl = f"{st['delta']:+.4f}" if "delta" in st and not np.isnan(st["delta"]) else "   --"
            pg = f"{st['p_aura_gt']:.4f}" if "p_aura_gt" in st and not np.isnan(st["p_aura_gt"]) else "--"
            pl = f"{st['p_aura_lt']:.4f}" if "p_aura_lt" in st and not np.isnan(st["p_aura_lt"]) else "--"
            flag = "  UNATTAINABLE (1/(n_ref+1) > alpha)" if st["unattainable"] else (
                f"  no alarm in {st['no_alarm_seeds']} seed(s)" if st["no_alarm_seeds"] else "")
            lines.append(f"  {name:52s} {ms_txt(st['f1']):>15s} {ms_txt(st['rec']):>15s} {ms_txt(st['fpr']):>15s} {dl:>7s} {pg:>9s} {pl:>8s} "
                         f"{st['n_ref']:7.0f} {st['ties']:5.1f} {st['no_alarm_seeds']:>3d}/{st['n']}{flag}")
    return S, specs


def validity_report(df, datasets, lines, NUM):
    """Realised FPR against what split-conformal theory predicts for the given reference size."""
    lines.append("")
    lines.append("=" * 118)
    lines.append("VALIDITY CHECK: realised benign FPR of the conformal rule against theory")
    lines.append("  expected FPR = floor(alpha*(n_ref+1))/(n_ref+1) for a tie-free score; sd combines calibration-set and test-set noise")
    lines.append("  for ONE seed; z = (mean FPR - expected) * sqrt(seeds) / sd  (|z| > 3 deserves a look; ties make the rule conservative).")
    lines.append("  The seeds share ONE test split, so z overstates the evidence when there are several seeds: read it as a pointer.")
    lines.append("  ECOD is EXPECTED to fail this check: PyOD's ECOD re-estimates its ECDFs on train u scored batch, so validation and")
    lines.append("  test scores come from different score functions (ECOD_JOINT scores both in one call and should pass).")
    lines.append("=" * 118)
    c = df[(df.rule == "C") & ~df.method.str.startswith("EV")]
    NUM["validity"] = []
    for ds in datasets:
        g = c[c.setting == ds]
        if not len(g):
            continue
        lines.append(f"\n{ds}")
        lines.append(f"  {'method':28s} {'ref':>3s} {'alpha':>6s} {'seeds':>5s} {'n_ref':>8s} {'mean FPR':>9s} {'expected':>9s} {'sd(1 seed)':>10s} {'z':>7s}  {'min..max FPR':>16s}")
        for (m, ref, a), h in g.groupby(["method", "ref", "alpha"], sort=False):
            n = float(h.n_ref.mean()); nb = float(h.n_test_benign.mean()); k = np.floor(a * (n + 1))
            exp = k / (n + 1)
            sd = float(np.sqrt(max(exp * (1 - exp), 1e-12) * (1.0 / (n + 2) + 1.0 / max(nb, 1))))
            z = (h.benign_fpr.mean() - exp) * np.sqrt(len(h)) / sd if sd > 0 else float("nan")
            NUM["validity"].append({"setting": ds, "method": m, "ref": ref, "alpha": float(a), "seeds": int(len(h)), "n_ref": n,
                                    "fpr_mean": float(h.benign_fpr.mean()), "expected": float(exp), "sd_one_seed": sd, "z": float(z)})
            lines.append(f"  {m:28s} {ref:>3s} {a:6.2f} {len(h):5d} {n:8.0f} {h.benign_fpr.mean():9.4f} {exp:9.4f} {sd:10.4f} {z:7.2f}  "
                         f"{h.benign_fpr.min():7.4f}..{h.benign_fpr.max():.4f}" + ("   <-- above theory" if z > 3 else ""))


def reproduction_report(df, v5_std, datasets, lines, NUM):
    lines.append("")
    lines.append("=" * 118)
    lines.append("REPRODUCTION: release-pipeline rows of the v6 run against the released standard_per_seed.csv (same seeds)")
    lines.append("=" * 118)
    if v5_std is None:
        lines.append("  standard_per_seed.csv not found -- skipped.")
        return
    v5 = v5_std[v5_std.test == "test"]
    pairs = [("AURA", "S", None, None, "V2_conf_S"), ("AURA", "C", "B", 0.05, "V2_conf_C05"), ("AURA", "C", "B", 0.01, "V2_conf_C01"),
             ("AURA_best_single", "C", "B", 0.05, "V2_best_single_C05"), ("ECOD", "S", None, None, "ECOD_S"),
             ("ECOD", "C", "AB", 0.05, "ECOD_C05"), ("ECOD", "C", "AB", 0.01, "ECOD_C01")]
    NUM["reproduction"] = []
    lines.append(f"  {'dataset':11s} {'rows of this run':30s} {'released variant':20s} {'seeds':>5s} {'F1 run':>8s} {'F1 file':>8s} {'max|dF1|':>9s} {'FPR run':>8s} {'FPR file':>8s}")
    for ds in datasets:
        for m, rule, ref, a, var in pairs:
            g = df[(df.setting == ds) & (df.method == m) & (df.rule == rule)]
            if rule == "C":
                g = g[(g.ref == ref) & (np.abs(g.alpha - a) < 1e-9)]
            r = v5[(v5.setting == ds) & (v5.variant == var)]
            j = g[["seed", "macro_f1", "benign_fpr"]].merge(r[["seed", "macro_f1", "benign_fpr"]], on="seed", suffixes=("_run", "_file"))
            if not len(j):
                continue
            rec = {"setting": ds, "run": f"{m}/{rule}" + (f"/{ref}/{a:g}" if rule == "C" else ""), "released": var, "seeds": int(len(j)),
                   "f1_run": float(j.macro_f1_run.mean()), "f1_file": float(j.macro_f1_file.mean()),
                   "max_abs_dF1": float((j.macro_f1_run - j.macro_f1_file).abs().max()),
                   "fpr_run": float(j.benign_fpr_run.mean()), "fpr_file": float(j.benign_fpr_file.mean())}
            NUM["reproduction"].append(rec)
            lines.append(f"  {ds:11s} {rec['run']:30s} {var:20s} {rec['seeds']:5d} {rec['f1_run']:8.4f} {rec['f1_file']:8.4f} {rec['max_abs_dF1']:9.4f} "
                         f"{rec['fpr_run']:8.4f} {rec['fpr_file']:8.4f}")
    lines.append("  (ECOD is deterministic: max|dF1| must be ~0. AURA rows differ slightly because the GPU autoencoder and PyOD's LUNAR")
    lines.append("   are not bit-reproducible; see NOTES_part1.md.)")


def rule_cost_table(C, df, datasets, args, NUM, lines):
    methods = [("AURA", "AURA (fusion; release pipeline)"), ("AURA_unclipped", "AURA, evidences not clipped")] + \
              [(m, BASE_LABEL[m]) for m in BASE_ORDER if m in set(df.method.unique())]
    NUM["rule_cost"] = {}
    lines.append("")
    lines.append("=" * 118)
    lines.append("COST OF THE BOUND: Macro-F1 with the validation threshold (S) and with the conformal rule (alpha = 0.05, ref B)")
    lines.append("=" * 118)
    with open(os.path.join(args.out, "tab_rule_cost.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
                "\\caption{What the false-alarm bound costs each detector: Macro-F1 with the validation-selected threshold (S) and with the split-conformal rule at $\\alpha=0.05$ against reference $B$ (C), means over the seeds; FPR is the realised benign false-alarm rate of each rule.}\n"
                "\\label{tab:rule_cost}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "cccc" * len(datasets) + "}\n\\toprule\n")
        f.write("& " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{d}}}" for d in datasets) + "\\\\\n"
                + " ".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(datasets))) + "\n")
        f.write("Detector & " + " & ".join(["F1 (S) & FPR (S) & F1 (C) & FPR (C)"] * len(datasets)) + "\\\\\n\\midrule\n")
        for m, lab in methods:
            cells, any_ = [], False
            txt = f"  {m:18s}"
            for ds in datasets:
                s, c = C.get(ds, m, "S"), C.get(ds, m, "C", "B", 0.05)
                if not len(s) or not len(c):
                    cells += ["--"] * 4
                    continue
                any_ = True
                NUM["rule_cost"].setdefault(m, {})[ds] = {"f1_S": float(s.macro_f1.mean()), "fpr_S": float(s.benign_fpr.mean()),
                                                         "f1_C": float(c.macro_f1.mean()), "fpr_C": float(c.benign_fpr.mean())}
                cells += [f"{s.macro_f1.mean():.3f}", f"{s.benign_fpr.mean():.3f}", f"{c.macro_f1.mean():.3f}", f"{c.benign_fpr.mean():.3f}"]
                txt += f" | {ds}: S {s.macro_f1.mean():.4f} (FPR {s.benign_fpr.mean():.4f}) -> C {c.macro_f1.mean():.4f} (FPR {c.benign_fpr.mean():.4f})"
            if any_:
                f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
                lines.append(txt)
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")


def temporal_table(args, NUM, lines):
    p5 = os.path.join(args.v5, "temporal_per_seed.csv")
    files = sorted(glob.glob(os.path.join(args.v6, "temporal_baselines_per_seed*.csv")))
    parts = []
    if os.path.exists(p5):
        parts.append(pd.read_csv(p5))
    new = pd.concat([pd.read_csv(f) for f in files], ignore_index=True, sort=False) if files else None
    if new is not None and len(new):
        if parts:   # ECOD / DAGMM are already in the released file: keep the released rows, report the new ones separately
            old_methods = set(parts[0].method.unique())
            parts.append(new[~new.method.isin(old_methods)])
        else:
            parts.append(new)
    if not parts:
        lines.append("\n[temporal] neither temporal_per_seed.csv nor temporal_baselines_per_seed*.csv found -- T3 skipped.")
        return
    tmp = pd.concat(parts, ignore_index=True, sort=False)
    TV = [("V2_conf_S", "AURA-S (Wed.\\ threshold)"), ("V2_conf_C05", "AURA-C $\\alpha$=0.05 (Wed.\\ calibration)"),
          ("V2_conf_C05_recal_unlabelled", "AURA-C $\\alpha$=0.05, label-free recal.\\ on Thu.")]
    for m, lab in (("LUNAR", "LUNAR"), ("AE", "AE"), ("IFOREST", "IForest"), ("DAGMM", "DAGMM"), ("ECOD", "ECOD"),
                   ("KNN", "kNN distance"), ("DIF", "DIF"), ("DEEPSVDD", "DeepSVDD")):
        if (tmp.method == m).any():
            TV += [(f"{m}_S", f"{lab} (Wed.\\ threshold)"), (f"{m}_C05", f"{lab} $\\alpha$=0.05 (Wed.\\ calibration)"),
                   (f"{m}_C05_recal_unlabelled", f"{lab} $\\alpha$=0.05, label-free recal.\\ on Thu.")]
    days = [d for d in ("thursday", "friday") if (tmp.test == d).any()]
    NUM["temporal"] = {}
    n_seed = int(tmp.groupby("variant").seed.nunique().max())
    with open(os.path.join(args.out, "tab_temporal_v6.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
                f"\\caption{{Day-ordered protocol on CICIDS2017 (mean$\\pm$std over {n_seed} seeds): fit on Monday and Tuesday benign traffic, calibrate on Wednesday, test on Thursday and Friday without refitting. "
                "Every detector is given the same three rules: the Wednesday validation threshold, the conformal rule at $\\alpha=0.05$ against the benign Wednesday calibration flows, and label-free re-calibration that rebuilds only the conformal reference from unlabelled Thursday traffic before scoring Friday. "
                "Oracle is the Macro-F1 of a test-chosen threshold on that day (diagnostic). Bold marks the best Macro-F1 per day among the rules that use no label of that day.}\n"
                "\\label{tab:temporal}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
                "& \\multicolumn{4}{c}{Thursday (web attacks, infiltration)} & \\multicolumn{4}{c}{Friday (botnet, port scan, DDoS)}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
                "Model / rule & Macro-F1 & ROC-AUC & Benign FPR & Oracle & Macro-F1 & ROC-AUC & Benign FPR & Oracle\\\\\n\\midrule\n")
        bestv = {d: max((tmp[(tmp.variant == v) & (tmp.test == d)].macro_f1.mean() for v, _ in TV
                         if len(tmp[(tmp.variant == v) & (tmp.test == d)])), default=float("nan")) for d in ("thursday", "friday")}
        lines.append("")
        lines.append("=" * 118)
        lines.append(f"DAY-ORDERED CICIDS2017 (T3): Macro-F1 mean+-std / ROC-AUC / benign FPR / oracle      [{n_seed} seeds]")
        lines.append("=" * 118)
        prev = None
        for var, lab in TV:
            c_, rec, txt = [], {}, f"  {var:34s}"
            head = var.split("_")[0]
            if prev is not None and head != prev:
                f.write("\\midrule\n")
            prev = head
            for day in ("thursday", "friday"):
                s = tmp[(tmp.variant == var) & (tmp.test == day)]
                if len(s):
                    f1 = ms(s.macro_f1)
                    if s.macro_f1.mean() >= bestv[day] - 0.0005:
                        f1 = "\\textbf{" + f1 + "}"
                    c_ += [f1, f"{s.roc_auc.mean():.3f}", f"{s.benign_fpr.mean():.3f}", f"{s.oracle_macro_f1.mean():.3f}"]
                    rec[day] = dict(f1=round(float(s.macro_f1.mean()), 4), f1_std=round(float(s.macro_f1.std(ddof=1)), 4) if len(s) > 1 else None,
                                    roc=round(float(s.roc_auc.mean()), 4), fpr=round(float(s.benign_fpr.mean()), 4),
                                    recall=round(float(s.recall.mean()), 4), oracle=round(float(s.oracle_macro_f1.mean()), 4), seeds=int(len(s)))
                    txt += f" | {day[:3]}: {ms_txt(s.macro_f1)} / {s.roc_auc.mean():.4f} / {s.benign_fpr.mean():.4f} / {s.oracle_macro_f1.mean():.4f}"
                else:
                    c_ += ["--"] * 4
                    txt += f" | {day[:3]}: --"
            if rec:
                NUM["temporal"][var] = rec
                f.write(lab + " & " + " & ".join(c_) + "\\\\\n")
                lines.append(txt)
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
        # paired tests AURA vs LUNAR per day (5 seeds: the smallest possible one-sided p is 1/32 = 0.031)
        for a_var, b_var in (("V2_conf_S", "LUNAR_S"), ("V2_conf_C05", "LUNAR_C05"), ("V2_conf_C05_recal_unlabelled", "LUNAR_C05_recal_unlabelled")):
            for day in ("thursday", "friday"):
                a = tmp[(tmp.variant == a_var) & (tmp.test == day)][["seed", "macro_f1"]]
                b = tmp[(tmp.variant == b_var) & (tmp.test == day)][["seed", "macro_f1"]]
                j = a.merge(b, on="seed", suffixes=("_a", "_b"))
                if len(j) >= 2:
                    pg, pl = paired_p(j.macro_f1_a.values, j.macro_f1_b.values), paired_p(j.macro_f1_b.values, j.macro_f1_a.values)
                    NUM["temporal"].setdefault("tests", []).append({"a": a_var, "b": b_var, "day": day, "pairs": int(len(j)),
                                                                    "delta": float((j.macro_f1_a - j.macro_f1_b).mean()), "p_a_gt_b": pg, "p_b_gt_a": pl})
                    lines.append(f"  paired Wilcoxon {a_var} vs {b_var} on {day}: delta = {(j.macro_f1_a - j.macro_f1_b).mean():+.4f}, "
                                 f"p(AURA better) = {pg:.4f}, p(LUNAR better) = {pl:.4f}  ({len(j)} pairs)")
    if new is not None and parts and len(parts) > 1 and os.path.exists(p5):
        both = set(new.method.unique()) & set(parts[0].method.unique())
        for m in sorted(both):
            j = new[new.method == m].merge(parts[0][parts[0].method == m], on=["variant", "test", "seed"], suffixes=("_run", "_file"))
            if len(j):
                lines.append(f"  check: {m} re-run against the released temporal file, max |d Macro-F1| = {(j.macro_f1_run - j.macro_f1_file).abs().max():.2e} "
                             f"over {len(j)} rows" + ("  (deterministic: must be ~0)" if m == "ECOD" else ""))


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    NUM, lines = {}, []
    df, files = load_main(args.v6)
    p_std = os.path.join(args.v5, "standard_per_seed.csv")
    v5_std = pd.read_csv(p_std) if os.path.exists(p_std) else None
    lines.append("AURA v6 -- every detector under the same conformal rule")
    lines.append(f"v6 folder: {args.v6}   v5 folder: {args.v5}   tables -> {args.out}")
    if df is None or not len(df):
        lines.append(f"\nNo conformal_baselines_per_seed*.csv in {args.v6}: tables T1/T2 skipped.")
    else:
        lines.append("files: " + ", ".join(os.path.basename(f) for f in files))
        if "quick" in df.columns and (df["quick"].fillna(0) > 0).any():
            lines.append("*** WARNING: these rows come from a --quick / subsampled run. Do NOT use the numbers in the paper. ***")
        datasets = [d for d in DS_ORDER if d in set(df.setting)] + sorted(set(df.setting) - set(DS_ORDER))
        cov = df[df.rule == "S"].groupby(["setting", "method"]).seed.nunique().unstack("setting")
        cov = cov.loc[[m for m in cov.index if not m.startswith("EV")]]
        lines.append("\nseeds available per method and dataset:")
        lines.append("  " + cov.reindex(columns=datasets).fillna(0).astype(int).to_string().replace("\n", "\n  "))
        unbal = [ds for ds in datasets if cov[ds].dropna().nunique() > 1]
        if unbal:
            lines.append(f"  NOTE: not every method has the same number of seeds on {unbal}; paired tests use the seeds in common.")
        C = Cells(df)
        alphas = sorted(set(float(a) for a in df.alpha.dropna().unique()), key=lambda a: (a != 0.05, a != 0.01, -a))
        NUM["datasets"] = datasets
        NUM["ref_method"] = args.ref_method
        for a in alphas:
            build_alpha_tables(C, df, datasets, a, args, NUM, lines)
        rule_cost_table(C, df, datasets, args, NUM, lines)
        validity_report(df, datasets, lines, NUM)
        reproduction_report(df, v5_std, datasets, lines, NUM)
        # the headline comparison of the audit, in words
        lines.append("")
        lines.append("=" * 118)
        lines.append("HEADLINE (alpha = 0.05, ref B): fusion against its best single evidence, clipped and not clipped")
        lines.append("=" * 118)
        for ds in datasets:
            def mean_of(m, ref="B"):
                g = C.get(ds, m, "C", ref, 0.05)
                return (float(g.macro_f1.mean()), int((g.alarm_rate == 0).sum()), len(g)) if len(g) else (float("nan"), 0, 0)
            a, au, b, bu = mean_of("AURA"), mean_of("AURA_unclipped"), mean_of("AURA_best_single"), mean_of("AURA_best_single_unclipped")
            e = mean_of("EV1_best_unclipped", "AB"); l = mean_of("LUNAR"); lab_ = mean_of("LUNAR", "AB")
            x1, y1 = C.paired(ds, ("AURA", "C", "B", 0.05), ("AURA_best_single", "C", "B", 0.05))
            x2, y2 = C.paired(ds, ("AURA_unclipped", "C", "B", 0.05), ("AURA_best_single_unclipped", "C", "B", 0.05))
            x3, y3 = C.paired(ds, ("AURA_unclipped", "C", "B", 0.05), ("EV1_best_unclipped", "C", "AB", 0.05))
            lines.append(f"  {ds:11s} released: fusion {a[0]:.4f} vs best single {b[0]:.4f} (no-alarm seeds {b[1]}/{b[2]}), p = {paired_p(x1, y1):.4f} | "
                         f"not clipped: fusion {au[0]:.4f} vs best single {bu[0]:.4f} (no-alarm seeds {bu[1]}/{bu[2]}), p = {paired_p(x2, y2):.4f}")
            lines.append(f"  {'':11s} best single evidence as one detector on A u B (not clipped): {e[0]:.4f}, p(fusion not clipped > it) = {paired_p(x3, y3):.4f} | "
                         f"LUNAR ref B {l[0]:.4f}, ref A u B {lab_[0]:.4f}")
    try:
        temporal_table(args, NUM, lines)
    except Exception as ex:
        lines.append(f"\n[temporal] table failed: {type(ex).__name__}: {ex}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "summary_v6_conformal.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "numbers_v6_conformal.json"), "w", encoding="utf-8") as f:
        json.dump(NUM, f, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)))
    print(f"\nWritten to {args.out}: " + ", ".join(sorted(os.listdir(args.out))))


if __name__ == "__main__":
    main()
