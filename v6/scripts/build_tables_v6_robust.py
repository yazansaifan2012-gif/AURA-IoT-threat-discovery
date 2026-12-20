# -*- coding: utf-8 -*-
r"""
build_tables_v6_robust.py  --  LaTeX tables + plain-text summary for the v6 robustness runs (part 2)
===================================================================================================
Reads only CSV/JSON files written by exp9_partitions.py, exp10_sensitivity_v5.py,
exp10_holdout_dos.py and exp7_aura_v5.py; tunes nothing.

  R1  tab_r1_partitions.tex   main comparison over P partitions x M seeds, train-only preprocessing:
                              Macro-F1 mean+-std at the validation threshold (rule S) and, under the
                              conformal rule at alpha = 0.05, Macro-F1 and realised benign FPR;
                              untuned and tuned baselines; one-sided paired Wilcoxon AURA-S vs LUNAR
                              (default and tuned) over the runs, matched on (partition, seed).
  R2  tab_r2_ciciot_v2.tex    CICIoT2023-v2 next to the paper's sample: AURA-S / AURA-C (0.05, 0.01),
                              size of reference B, the strongest baseline, unseen-family detection rates
                              (Mirai, DDoS, Recon, DDoS+DoS) and the DoS-in-validation count (M11).
  R3  tab_r3_sensitivity.tex  four-evidence sensitivity: AURA-S Macro-F1, AURA-C(0.05) Macro-F1 and FPR.
  summary_v6_robust.txt, numbers_v6_robust.json

Usage (project root; every input is optional, a missing one only drops its table)
  py build_tables_v6_robust.py                                   (reads results_v2\aura_v6)
  python build_tables_v6_robust.py --out_root /path/to/results_v2 --release_results results
  py build_tables_v6_robust.py --results_dir aura_v6_quick --include_quick                 (dry run)
"""
import os
import re
import sys
import glob
import json
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DS_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIoT2023-v2", "CICIDS2017"]
BASE_ORDER = ["LUNAR", "AE", "IFOREST", "ECOD", "DIF", "DAGMM", "HSTREES", "DEEPSVDD"]
LABEL = {"LUNAR": "LUNAR", "AE": "AE", "IFOREST": "IForest", "ECOD": "ECOD", "DIF": "DIF", "DAGMM": "DAGMM",
         "HSTREES": "HS-Trees", "DEEPSVDD": "Deep SVDD", "GBDT": "GBDT (supervised)"}
FAMNAME = {"ddos": "DDoS", "dos": "DoS", "mirai": "Mirai", "recon": "Recon", "spoofing": "Spoofing",
           "ransomware": "Ransomware", "backdoor": "Backdoor"}
OUT_LINES, NUM = [], {}


def say(s=""):
    print(s)
    OUT_LINES.append(s)


def under(root, p):
    p = os.path.expanduser(p)
    if os.sep == "/":
        p = p.replace("\\", "/")
    return p if (os.path.isabs(p) or not root) else os.path.join(os.path.expanduser(root), p)


def ms(x, d=3):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "--"
    return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def paired(a, b):
    """one-sided paired Wilcoxon (a > b), two-sided p, wins/ties/losses; a, b aligned arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    res = {"n": int(len(d)), "delta": float(d.mean()) if len(d) else float("nan"),
           "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}
    if len(d) < 2 or np.all(d == 0):
        res.update(p_greater=1.0 if len(d) else float("nan"), p_two=1.0 if len(d) else float("nan"))
        return res
    try:
        res["p_greater"] = float(wilcoxon(d, zero_method="wilcox", alternative="greater").pvalue)
        res["p_two"] = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        res["p_greater"] = res["p_two"] = 1.0
    return res


def read_many(pattern, exclude=("_done", "_config", ".bak")):
    files = [f for f in sorted(glob.glob(pattern)) if not any(e in os.path.basename(f) for e in exclude)]
    frames = []
    for f in files:
        try:
            d = pd.read_csv(f)
            d["_file"] = os.path.basename(f)
            frames.append(d)
        except Exception as ex:
            say(f"  (could not read {f}: {ex})")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), files


def ds_sort(names):
    return sorted(names, key=lambda d: (DS_ORDER.index(d) if d in DS_ORDER else 99, d))


def plain(s):
    """LaTeX cell -> console text."""
    s = str(s).replace("$\\pm$", " +- ").replace("\\quad ", "  ").replace("\\alpha", "alpha").replace("\\%", "%")
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    return s.replace("$", "").replace("{", "").replace("}", "").replace("\\_", "_")


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


# ----------------------------------------------------------------------------
# R1
# ----------------------------------------------------------------------------
def r1(args, out_dir):
    df, files = read_many(os.path.join(args.results_dir, "partitions_per_run*.csv"))
    say("=" * 78 + "\nR1  partitions x seeds, train-only preprocessing\n" + "=" * 78)
    if df.empty:
        say("  no partitions_per_run*.csv -> R1 skipped")
        return
    say(f"  files: {files}")
    if not args.include_quick and "quick" in df:
        nq = int((df.quick == 1).sum())
        df = df[df.quick != 1]
        if nq:
            say(f"  {nq} rows of --quick runs ignored (use --include_quick to keep them)")
    df = df[df.fit_scope == args.fit_scope]
    if df.empty:
        say(f"  no rows with fit_scope={args.fit_scope} -> R1 skipped")
        return
    df = df[df.test == "test"].copy()
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    df["run"] = df["split_seed"].astype(int).astype(str) + "/" + df["seed"].astype(int).astype(str)
    dss = ds_sort(df.setting.unique())
    # method rows: (label, selector)
    def sel(method, rule, tuned=0, alpha=None, variant=None):
        m = (df.method == method) & (df.rule == rule) & (df.tuned == tuned)
        if alpha is not None:
            m &= np.isclose(df.alpha, alpha)
        if variant is not None:
            m &= df.variant == variant
        return df[m]
    rows = [("AURA (ours)", "AURA", 0, "V2_conf"), ("\\quad best single evidence", "AURA-best-single", 0, "V2_best_single")]
    present = set(df.method.unique())
    for b in BASE_ORDER:
        if b in present:
            rows.append((LABEL[b], b, 0, None))
            if ((df.method == b) & (df.tuned == 1)).any():
                rows.append((f"\\quad {LABEL[b]} tuned on V$_{{\\mathrm{{sel}}}}$", b, 1, None))
    gb = "GBDT" in present
    NUM["R1"] = {}
    cells = {}
    for lab, meth, tuned, vstem in rows + ([("GBDT (supervised)", "GBDT", 0, None)] if gb else []):
        for ds in dss:
            d = df[df.setting == ds]
            s = d[(d.method == meth) & (d.rule == "S") & (d.tuned == tuned)]
            c = d[(d.method == meth) & (d.rule == "C") & (d.tuned == tuned) & np.isclose(d.alpha, 0.05)]
            if vstem:
                s, c = s[s.variant == vstem + "_S"], c[c.variant == vstem + "_C05"]
            cells[(lab, ds)] = (s, c)
            if len(s):
                NUM["R1"].setdefault(ds, {})[re.sub(r"\\[a-z]+(\{[^}]*\})?|[${}]", "", lab).strip()] = {
                    "n_runs": int(len(s)), "S_macro_f1_mean": float(s.macro_f1.mean()), "S_macro_f1_std": float(s.macro_f1.std(ddof=1)) if len(s) > 1 else 0.0,
                    "S_roc_auc_mean": float(s.roc_auc.mean()),
                    "C05_macro_f1_mean": float(c.macro_f1.mean()) if len(c) else None,
                    "C05_benign_fpr_mean": float(c.benign_fpr.mean()) if len(c) else None}
    # significance AURA-S vs LUNAR (default, tuned) and AURA-C vs LUNAR-C, matched on runs
    sig = {}
    for ds in dss:
        d = df[df.setting == ds]
        a = d[(d.method == "AURA") & (d.variant == "V2_conf_S")].set_index("run").macro_f1
        ac = d[(d.method == "AURA") & (d.variant == "V2_conf_C05")].set_index("run").macro_f1
        sig[ds] = {}
        for tag, t in (("LUNAR", 0), ("LUNAR tuned", 1)):
            l = d[(d.method == "LUNAR") & (d.rule == "S") & (d.tuned == t)].set_index("run").macro_f1
            lc = d[(d.method == "LUNAR") & (d.rule == "C") & (d.tuned == t) & np.isclose(d.alpha, 0.05)].set_index("run").macro_f1
            k = a.index.intersection(l.index)
            if len(k):
                sig[ds][tag + " (S)"] = paired(a[k].values, l[k].values)
            k2 = ac.index.intersection(lc.index)
            if len(k2):
                sig[ds][tag + " (C, alpha=0.05)"] = paired(ac[k2].values, lc[k2].values)
        # strongest unsupervised baseline by mean (S)
        b = d[(d.rule == "S") & d.method.isin(BASE_ORDER)]
        if len(b):
            mm = b.groupby(["method", "tuned"]).macro_f1.mean()
            (bm, bt) = mm.idxmax()
            l = b[(b.method == bm) & (b.tuned == bt)].set_index("run").macro_f1
            k = a.index.intersection(l.index)
            sig[ds]["strongest"] = {"method": bm + (" tuned" if bt else ""), **paired(a[k].values, l[k].values)}
        # variation over partitions (mean of AURA-S per partition)
        if len(a):
            per_part = d[(d.method == "AURA") & (d.variant == "V2_conf_S")].groupby("split_seed").macro_f1.mean()
            sig[ds]["aura_s_partition_means"] = {str(k_): float(v) for k_, v in per_part.items()}
    NUM["R1_sig"] = sig
    # ---- LaTeX
    n_runs = {ds: int(cells[("AURA (ours)", ds)][0].shape[0]) for ds in dss}
    P = df.split_seed.nunique()
    M = df.seed.nunique()
    with open(os.path.join(out_dir, "tab_r1_partitions.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n")
        f.write("\\caption{Main comparison repeated on " + f"{P} random stratified 60/20/20 partitions $\\times$ {M} model seeds "
                "with every preprocessing statistic (medians, category maps, scaler) fitted on the training rows of each partition. "
                "Every method sees the same partitions and features. S: Macro-F1 (mean$\\pm$std over the runs) at the threshold with "
                "the best validation Macro-F1; C: Macro-F1 / realised benign false-alarm rate under the split-conformal rule at "
                "$\\alpha=0.05$ with the same benign calibration rows. Tuned rows choose LUNAR's neighbour count and the number of "
                "Isolation-Forest trees by Macro-F1 on the labelled validation rows AURA selects on. "
                "$^{\\dagger}$/$^{\\ddagger}$: AURA exceeds LUNAR (default / tuned) under the same rule, one-sided paired Wilcoxon $p\\le0.05$ over the runs.}\n")
        f.write("\\label{tab:r1_partitions}\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n")
        f.write("\\begin{tabular}{l" + "cc" * len(dss) + "}\n\\toprule\n")
        f.write("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{esc(ds)} ($n={n_runs[ds]}$)}}" for ds in dss) + "\\\\\n")
        f.write(" ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(dss))) + "\n")
        f.write("Method & " + " & ".join(["S: Macro-F1 & C: Macro-F1 / FPR"] * len(dss)) + "\\\\\n\\midrule\n")
        best = {}
        for ds in dss:
            vals = [cells[(lab, ds)][0].macro_f1.mean() for lab, *_ in rows if len(cells[(lab, ds)][0])]
            best[ds] = max(vals) if vals else np.nan
        for lab, meth, tuned, vstem in rows + ([("GBDT (supervised)", "GBDT", 0, None)] if gb else []):
            if lab.startswith("GBDT"):
                f.write("\\midrule\n")
            out = []
            for ds in dss:
                s, c = cells[(lab, ds)]
                t = ms(s.macro_f1)
                if len(s) and not lab.startswith("GBDT") and s.macro_f1.mean() >= best[ds] - 0.0005:
                    t = "\\textbf{" + t + "}"
                if meth == "AURA":
                    if sig[ds].get("LUNAR (S)", {}).get("p_greater", 1) <= 0.05:
                        t += "$^{\\dagger}$"
                    if sig[ds].get("LUNAR tuned (S)", {}).get("p_greater", 1) <= 0.05:
                        t += "$^{\\ddagger}$"
                out.append(t)
                if len(c):
                    tc = f"{c.macro_f1.mean():.3f} / {c.benign_fpr.mean():.3f}"
                    if meth == "AURA":
                        if sig[ds].get("LUNAR (C, alpha=0.05)", {}).get("p_greater", 1) <= 0.05:
                            tc += "$^{\\dagger}$"
                        if sig[ds].get("LUNAR tuned (C, alpha=0.05)", {}).get("p_greater", 1) <= 0.05:
                            tc += "$^{\\ddagger}$"
                    out.append(tc)
                else:
                    out.append("--")
            f.write(lab + " & " + " & ".join(out) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    # ---- text
    for ds in dss:
        say(f"\n  {ds}  ({n_runs[ds]} AURA runs)")
        for lab, meth, tuned, vstem in rows + ([("GBDT (supervised)", "GBDT", 0, None)] if gb else []):
            s, c = cells[(lab, ds)]
            if len(s):
                plain = re.sub(r"\\quad |\$|\\mathrm|[{}_]", "", lab).replace("V sel", "V_sel")
                say(f"    {plain:34s} S {s.macro_f1.mean():.4f} +- {s.macro_f1.std(ddof=1) if len(s) > 1 else 0:.4f}"
                    + (f" | C(0.05) {c.macro_f1.mean():.4f}, FPR {c.benign_fpr.mean():.4f}" if len(c) else ""))
        for k, v in sig[ds].items():
            if k == "aura_s_partition_means":
                say(f"    AURA-S mean per partition: " + ", ".join(f"{p}: {m:.4f}" for p, m in v.items()))
            else:
                say(f"    AURA vs {k}: delta {v['delta']:+.4f}, wins/ties/losses {v['wins']}/{v['ties']}/{v['losses']}, "
                    f"p(one-sided) {v['p_greater']:.4g}, p(two-sided) {v['p_two']:.4g}")
    clip = df[df.rule == "Sclip"]
    if len(clip):
        a = df[(df.rule == "S") & df.method.isin(BASE_ORDER)].groupby(["setting", "method", "tuned"]).macro_f1.mean()
        b = clip.groupby(["setting", "method", "tuned"]).macro_f1.mean()
        dd = (a - b).dropna()
        say(f"\n  baselines, rule S (unclipped scores) minus the paper's clipped protocol (Sclip): "
            f"max |difference| {dd.abs().max():.4f}" if len(dd) else "")
    tun = os.path.join(args.results_dir, "partitions_tuning.jsonl")
    if os.path.exists(tun):
        recs = [json.loads(l) for l in open(tun, encoding="utf-8") if l.strip()]
        recs = [r for r in recs if args.include_quick or not r.get("quick")]
        if recs:
            t = pd.DataFrame(recs)
            say("\n  values chosen by the validation search (count over runs):")
            for (ds, m), g in t.groupby(["setting", "method"]):
                say(f"    {ds} {m}: " + ", ".join(f"{k}: {v}" for k, v in g.chosen.value_counts().sort_index().items()))
            NUM["R1_tuning"] = {f"{ds}/{m}": {str(k): int(v) for k, v in g.chosen.value_counts().items()}
                                for (ds, m), g in t.groupby(["setting", "method"])}


# ----------------------------------------------------------------------------
# R2
# ----------------------------------------------------------------------------
def holdout_rates(df, holdout_tag):
    """detection rate on the held-out family = recall on the 'holdout' test of the given variants."""
    out = {}
    for v in ("V2_conf_S", "V2_conf_C05", "V2_best_single_S"):
        s = df[(df.variant == v) & (df.test == "holdout")].recall
        out[v] = (float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0, int(len(s))) if len(s) else None
    return out


def r2(args, out_dir):
    say("\n" + "=" * 78 + "\nR2  CICIoT2023: paper sample against the documented v2 sample\n" + "=" * 78)
    rel = args.release_results
    old_std = os.path.join(rel, "aura_v5", "standard_per_seed.csv")
    new_std = os.path.join(args.v2_dir, "standard_per_seed.csv")
    cols = {}
    if os.path.exists(old_std):
        d = pd.read_csv(old_std)
        cols["paper sample"] = d[(d.setting == args.old_name) & (d.test == "test")]
    else:
        say(f"  {old_std} not found (paper sample column left empty)")
    if os.path.exists(new_std):
        d = pd.read_csv(new_std)
        names = d.setting.unique().tolist()
        pick = args.v2_name if args.v2_name in names else (names[0] if names else None)
        cols["v2 sample"] = d[(d.setting == pick) & (d.test == "test")]
    else:
        say(f"  {new_std} not found (run exp7 standard on CICIOT2023_v2 first)")
    if not cols:
        say("  R2 skipped")
        return
    sel_old = os.path.join(rel, "aura_v5", "selection_per_seed.csv")
    nB = {}
    if os.path.exists(sel_old):
        s = pd.read_csv(sel_old)
        s = s[s.setting == args.old_name]
        if len(s):
            nB["paper sample"] = int(s.n_ref_B.median())
    js = glob.glob(os.path.join(args.v2_dir, "per_seed", "*_selection.json"))
    vals = []
    for j in js:
        try:
            r = json.load(open(j))
            if "/" not in str(r.get("setting", "")):
                vals.append(int(r["n_ref_B"]))
        except Exception:
            pass
    if vals:
        nB["v2 sample"] = int(np.median(vals))
    # baselines on the same partition: exp9 rows with fit_scope=all, split 42
    bl = {}
    old_ext = os.path.join(rel, "baselines_v4", "ext_v4", "comparison_extended_per_seed.csv")
    if os.path.exists(old_ext):
        e = pd.read_csv(old_ext)
        e = e[(e.dataset == args.old_name) & (e.method == "LUNAR")]
        if len(e):
            bl["paper sample"] = ("LUNAR", e.macro_f1.values)
    pp, _ = read_many(os.path.join(args.results_dir, "partitions_per_run*.csv"))
    if len(pp):
        if not args.include_quick and "quick" in pp:
            pp = pp[pp.quick != 1]
        b = pp[(pp.setting == args.v2_name) & (pp.fit_scope == "all") & (pp.split_seed == 42) & (pp.rule == "S")
               & (pp.tuned == 0) & pp.method.isin(BASE_ORDER)]
        if len(b):
            mm = b.groupby("method").macro_f1.mean()
            bm = mm.idxmax()
            bl["v2 sample"] = (bm, b[b.method == bm].macro_f1.values)
    # holdouts
    hold = {"paper sample": {}, "v2 sample": {}}
    for f in glob.glob(os.path.join(rel, "aura_v5", f"holdout_{args.old_name}_*_per_seed.csv")):
        fam = os.path.basename(f)[len(f"holdout_{args.old_name}_"):-len("_per_seed.csv")]
        hold["paper sample"][fam] = holdout_rates(pd.read_csv(f), fam)
    for f in glob.glob(os.path.join(args.v2_dir, "holdout_*_per_seed.csv")):
        m = re.match(r"holdout_(.+?)_([a-z_]+)_per_seed\.csv$", os.path.basename(f))
        if m:
            hold["v2 sample"][m.group(2)] = holdout_rates(pd.read_csv(f), m.group(2))
    hd, _ = read_many(os.path.join(args.results_dir, "holdout_dos_per_seed*.csv"))
    if len(hd):
        if not args.include_quick and "quick" in hd:
            hd = hd[hd.quick != 1]
        for (st, ho), g in hd.groupby(["setting", "holdout"]):
            col = "paper sample" if st == args.old_name else ("v2 sample" if st == args.v2_name else None)
            if col and ho not in hold[col]:
                hold[col][ho] = holdout_rates(g, ho)
    counts = {}
    for f in glob.glob(os.path.join(args.results_dir, "holdout_dos_counts_*.json")):
        c = json.load(open(f))
        if c.get("quick") and not args.include_quick:
            continue
        counts[c["dataset"]] = c
    NUM["R2"] = {"n_ref_B": nB, "holdout": hold, "dos_counts": counts}
    names = [c for c in ("paper sample", "v2 sample") if c in cols or hold[c]]

    def v(c, var, met="macro_f1"):
        d = cols.get(c)
        if d is None:
            return "--"
        x = d[d.variant == var][met]
        return ms(x) if len(x) else "--"
    lines = [("AURA-S Macro-F1", lambda c: v(c, "V2_conf_S")),
             ("AURA-C ($\\alpha$=0.05) Macro-F1", lambda c: v(c, "V2_conf_C05")),
             ("\\quad realised benign FPR", lambda c: v(c, "V2_conf_C05", "benign_fpr")),
             ("AURA-C ($\\alpha$=0.01) Macro-F1", lambda c: v(c, "V2_conf_C01")),
             ("\\quad realised benign FPR", lambda c: v(c, "V2_conf_C01", "benign_fpr")),
             ("$|B|$ (benign reference of the fused p-value)", lambda c: str(nB.get(c, "--"))),
             ("Strongest baseline, Macro-F1", lambda c: (f"{esc(LABEL.get(bl[c][0], bl[c][0]))} {ms(bl[c][1])}" if c in bl else "--"))]
    fams = sorted(set(k for c in hold for k in hold[c]), key=lambda k: (k.count("_"), k))
    for fam in fams:
        famtxt = "+".join(FAMNAME.get(x, x) for x in fam.split("_"))
        lines.append((f"Unseen {esc(famtxt)}: detection rate S / C",
                      lambda c, fam=fam: (f"{hold[c][fam]['V2_conf_S'][0]:.3f} / {hold[c][fam]['V2_conf_C05'][0]:.3f}"
                                          if fam in hold[c] and hold[c][fam]['V2_conf_S'] and hold[c][fam]['V2_conf_C05'] else "--")))
    cnt_txt = {}
    for c, nm in (("paper sample", args.old_name), ("v2 sample", args.v2_name)):
        if nm in counts:
            k = counts[nm]
            cnt_txt[c] = f"{k['n_counted_val']:,} ({100 * k['share_of_val_attacks']:.1f}\\%)"
    if cnt_txt:
        lines.append(("DoS rows in validation when only DDoS is held out", lambda c: cnt_txt.get(c, "--")))
    with open(os.path.join(out_dir, "tab_r2_ciciot_v2.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[!t]\n\\centering\\footnotesize\n\\caption{CICIoT2023: the sample used in the paper "
                "against a documented sample of the official CSV release built by \\texttt{make\\_ciciot2023\\_sample.py} "
                "(seeded file order, all benign flows of the files used, stratified attack sample; manifest with SHA-256 "
                "digests). Same protocol, split and seeds; mean$\\pm$std over the seeds. Detection rate: share of the "
                "flows of a family removed from training and validation that are flagged.}\n\\label{tab:r2_ciciot_v2}\n")
        f.write("\\begin{tabular}{l" + "c" * len(names) + "}\n\\toprule\n & " + " & ".join(n.capitalize() for n in names) + "\\\\\n\\midrule\n")
        for lab, fn in lines:
            f.write(lab + " & " + " & ".join(fn(c) for c in names) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    for lab, fn in lines:
        say(f"  {plain(lab):55s} " + " | ".join(f"{c}: {plain(fn(c))}" for c in names))


# ----------------------------------------------------------------------------
# R3
# ----------------------------------------------------------------------------
def r3(args, out_dir):
    df, files = read_many(os.path.join(args.results_dir, "sensitivity_v5_per_seed*.csv"))
    say("\n" + "=" * 78 + "\nR3  sensitivity of the four-evidence model\n" + "=" * 78)
    if df.empty:
        say("  no sensitivity_v5_per_seed*.csv -> R3 skipped")
        return
    if not args.include_quick and "quick" in df:
        df = df[df.quick != 1]
    if df.empty:
        say("  only --quick rows -> R3 skipped (use --include_quick)")
        return
    dss = ds_sort(df.setting.unique())
    order = []
    for f_, v_ in df[["factor", "value"]].drop_duplicates().itertuples(index=False):
        order.append((f_, str(v_)))
    fac_rank = {"default": 0, "latent_dim": 1, "k_clusters": 2, "cal_frac": 3, "cal_size": 4, "grid_step": 5}

    def vkey(x):
        try:
            return (0, float(x))
        except ValueError:
            return (1, x)
    order = sorted(set(order), key=lambda t: (fac_rank.get(t[0], 9), vkey(t[1])))
    names = {"default": "Default (latent 16, adaptive $K$, $|V_{\\mathrm{cal}}|$ = half of the benign validation rows, step 0.1)",
             "latent_dim": "Latent dimension", "k_clusters": "Clusters $K$", "cal_frac": "Calibration share of benign validation rows",
             "cal_size": "$|V_{\\mathrm{cal}}|$ cap ($|A|=|B|$ = half)", "grid_step": "Weight-grid step"}
    NUM["R3"] = {}
    with open(os.path.join(out_dir, "tab_r3_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n\\caption{Sensitivity of the four-evidence AURA, one factor "
                "at a time (mean$\\pm$std over " + f"{df.seed.nunique()}" + " seeds on every dataset; "
                + ("train-only" if set(df.fit_scope.unique()) == {"train"} else "whole-dataset") +
                " preprocessing, split seed " + ", ".join(str(x) for x in sorted(df.split_seed.unique())) + "). S: AURA-S "
                "Macro-F1; C: AURA-C Macro-F1 / realised benign false-alarm rate at $\\alpha=0.05$. Latent dimension, $K$ "
                "and the calibration share retrain the model; the cap on $|V_{\\mathrm{cal}}|$ and the grid step reuse it.}\n"
                "\\label{tab:r3_sensitivity}\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n")
        f.write("\\begin{tabular}{ll" + "cc" * len(dss) + "}\n\\toprule\n")
        f.write("& & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{esc(ds)}}}" for ds in dss) + "\\\\\n")
        f.write(" ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(dss))) + "\n")
        f.write("Factor & Value & " + " & ".join(["S & C"] * len(dss)) + "\\\\\n\\midrule\n")
        last = None
        for fac, val in order:
            if last is not None and fac != last:
                f.write("\\addlinespace\n")
            lab = names.get(fac, esc(fac)) if fac != last else ""
            if fac == "default":
                lab, vv = "\\multicolumn{2}{l}{" + names["default"] + "}", None
            else:
                vv = val
            cells = []
            for ds in dss:
                d = df[(df.setting == ds) & (df.factor == fac) & (df.value.astype(str) == val)]
                s = d[d.variant == "V2_conf_S"]
                c = d[d.variant == "V2_conf_C05"]
                cells.append(ms(s.macro_f1) if len(s) else "--")
                cells.append(f"{c.macro_f1.mean():.3f} / {c.benign_fpr.mean():.3f}" if len(c) else "--")
                if len(s):
                    NUM["R3"].setdefault(ds, {})[f"{fac}={val}"] = {
                        "S_mean": float(s.macro_f1.mean()), "S_std": float(s.macro_f1.std(ddof=1)) if len(s) > 1 else 0.0,
                        "C05_mean": float(c.macro_f1.mean()) if len(c) else None,
                        "C05_fpr": float(c.benign_fpr.mean()) if len(c) else None, "n": int(len(s)),
                        "k_selected": sorted(set(int(x) for x in s.k_clusters.dropna()))}
            if fac == "default":
                f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
            else:
                f.write(f"{lab} & {esc(vv)} & " + " & ".join(cells) + "\\\\\n")
            last = fac
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    for ds in dss:
        say(f"\n  {ds}")
        for k, v in NUM["R3"].get(ds, {}).items():
            say(f"    {k:22s} S {v['S_mean']:.4f} +- {v['S_std']:.4f} | C(0.05) "
                + (f"{v['C05_mean']:.4f}, FPR {v['C05_fpr']:.4f}" if v['C05_mean'] is not None else "--")
                + f" | n={v['n']} | K={v['k_selected']}")
        g = NUM["R3"].get(ds, {})
        if g:
            sv = [v["S_mean"] for v in g.values()]
            say(f"    range of AURA-S means over all configurations: {min(sv):.4f} .. {max(sv):.4f} (spread {max(sv) - min(sv):.4f})")


def main():
    p = argparse.ArgumentParser(description="v6 robustness tables (part 2)")
    p.add_argument("--out_root", type=str, default="results_v2", help="as in the run scripts (default results_v2)")
    p.add_argument("--results_dir", type=str, default="aura_v6", help="relative to --out_root")
    p.add_argument("--v2_dir", type=str, default=None, help="exp7 results on CICIoT2023-v2 (default <results_dir>/ciciot2023_v2)")
    p.add_argument("--release_results", type=str, default=None,
                   help="folder holding aura_v5/ and baselines_v4/ of the paper's runs "
                        "(default: results, else <out_root>)")
    p.add_argument("--tables_dir", type=str, default=None, help="default <results_dir>/tables")
    p.add_argument("--fit_scope", type=str, default="train", help="R1 uses rows of this preprocessing scope")
    p.add_argument("--old_name", type=str, default="CICIoT2023")
    p.add_argument("--v2_name", type=str, default="CICIoT2023-v2")
    p.add_argument("--include_quick", action="store_true", help="keep rows of --quick runs (smoke test only)")
    args = p.parse_args()
    args.results_dir = under(args.out_root, args.results_dir)
    args.v2_dir = under(args.out_root, args.v2_dir) if args.v2_dir else os.path.join(args.results_dir, "ciciot2023_v2")
    if args.release_results is None:
        cands = ["results", os.path.expanduser(args.out_root or "results_v2")]
        args.release_results = next((c for c in cands if os.path.exists(os.path.join(c, "aura_v5", "standard_per_seed.csv"))),
                                    "results")
    args.release_results = os.path.expanduser(args.release_results)
    out_dir = under(args.out_root, args.tables_dir) if args.tables_dir else os.path.join(args.results_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    say(f"build_tables_v6_robust: results {args.results_dir} | release {args.release_results} | tables -> {out_dir}")
    for fn in (r1, r2, r3):
        try:
            fn(args, out_dir)
        except Exception as ex:
            import traceback
            say(f"  {fn.__name__.upper()} FAILED: {type(ex).__name__}: {ex}")
            say(traceback.format_exc())
    with open(os.path.join(out_dir, "summary_v6_robust.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT_LINES) + "\n")
    with open(os.path.join(out_dir, "numbers_v6_robust.json"), "w", encoding="utf-8") as f:
        json.dump(NUM, f, indent=1, default=str)
    print(f"\nwritten: {out_dir}{os.sep}tab_r1_partitions.tex, tab_r2_ciciot_v2.tex, tab_r3_sensitivity.tex, "
          f"summary_v6_robust.txt, numbers_v6_robust.json")


if __name__ == "__main__":
    main()
