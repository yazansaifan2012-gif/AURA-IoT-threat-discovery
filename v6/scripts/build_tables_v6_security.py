r"""
build_tables_v6_security.py
===========================
LaTeX (booktabs) tables S1 to S6 from the outputs of exp12_security.py (part 4 of the v6 bundle).

  S1  training contamination (R2-6): AURA, LUNAR, IForest at c = 0 ... 0.10; S rule Macro-F1, C(alpha)
      Macro-F1 / recall / realised benign FPR; the same rule with the final reference B contaminated at c.
      Panel b: B contaminated at r on the CLEAN fit (what an unverified reference alone does to the bound).
  S2  orientation on unseen families (R1-4): hold-out recall (S and C(alpha)) and test Macro-F1 with learned
      sigma_k and with sigma_k = +1; mean number of inverted evidences; exact two-sided Wilcoxon on the
      paired hold-out recall at C(alpha).
  S3  sensitivity of the composite objective J (R1-6): selected latent / raw detector (most frequent over
      seeds, with its count), mean weights, Macro-F1 under S and C(alpha), recall under C(alpha).
  S4  feature-space mimicry (R2-6): recall against lambda under C(alpha) and S, per method (target and
      feature set selectable; default nearest benign flow, attacker-controllable features).
  S5  alarms per day (R2-5): benign flows, nominal alpha x benign, benign alarms, all alarms, ratio; per
      hour statistics when the per-day files carried timestamps (else per-day and per-file only).
  S6  further IoT datasets and host-disjoint splits (R2-7, R2-2): AURA and the baselines under the S rule
      and the same conformal rule (reference B).

Usage
  python build_tables_v6_security.py --results_dir results_v2/aura_v6
  python build_tables_v6_security.py --results_dir results_v2/aura_v6_quick --alpha 0.05 --target nn --feat_set attacker
Outputs  <results_dir>/tables_v6_security<tag>.tex and one CSV per table (s1_contamination<tag>.csv, ...)
Missing inputs are skipped with a note; every table states the number of seeds it averages.
"""
import os
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHOD_NAME = {"AURA": "AURA", "LUNAR": "LUNAR", "IFOREST": "IForest", "AE": "Autoencoder", "ECOD": "ECOD",
               "ECOD_JOINT": "ECOD", "KNN": "kNN", "DIF": "DIF", "DAGMM": "DAGMM", "DEEPSVDD": "DeepSVDD"}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
DATA_ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017", "NF-ToN-IoT-v2", "NF-BoT-IoT-v2", "IoT-23"]


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def ms(x, d=3):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "--"
    if len(x) == 1:
        return f"{x[0]:.{d}f}"
    return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}"


def mean(x):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def wil2(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    try:
        return float(wilcoxon(d, alternative="two-sided", mode="exact").pvalue)
    except TypeError:
        return float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
    except ValueError:
        return np.nan


SPLIT_ORDER = {"random": 0, "host": 1, "time": 2}


def dsort(names):
    def key(n):
        base = n.split("/")[0].split("|")[0]
        split = n.split("|")[1] if "|" in n else ""
        return (DATA_ORDER.index(base) if base in DATA_ORDER else 99, base, SPLIT_ORDER.get(split, 9), n)
    return sorted(names, key=key)


def load(results_dir, name, tag):
    p = os.path.join(results_dir, f"security_{name}_per_seed{tag}.csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        print(f"[tables] {os.path.basename(p)} not found -- table skipped")
        return None
    d = pd.read_csv(p)
    return d


def is_alpha(d, a):
    return (d["rule"] == "C") & ((pd.to_numeric(d["alpha"], errors="coerce") - a).abs() < 1e-9)


def table(caption, label, colspec, header, body, notes=None, size="\\footnotesize"):
    out = [r"\begin{table*}[t]", r"\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", r"\toprule"] + header + [r"\midrule"] + body + [r"\bottomrule",
                                                                                            r"\end{tabular}"]
    if notes:
        out.append(r"\par\smallskip\parbox{0.95\textwidth}{\scriptsize " + notes + "}")
    out.append(r"\end{table*}")
    return "\n".join(out)


# =============================================================================================
def s1(d, a, out_csv):
    if d is None:
        return ""
    at = is_alpha(d, a)
    recs, body = [], []
    for ds in dsort(d.setting.unique()):
        x = d[d.setting == ds]
        for c in sorted(x.contam_train.dropna().unique()):
            xc = x[x.contam_train == c]
            for m in [m for m in ("AURA", "LUNAR", "IFOREST") if m in set(xc.method)] + \
                     sorted(set(xc.method) - {"AURA", "LUNAR", "IFOREST"}):
                xm = xc[xc.method == m]
                S = xm[xm.rule == "S"]
                C = xm[at.loc[xm.index] & (xm.ref == "B")]
                Bc = xm[at.loc[xm.index] & (xm.ref == "B_contam") & ((xm.contam_ref - c).abs() < 1e-9)]
                n = xm.seed.nunique()
                r = {"dataset": ds, "c": c, "method": m, "seeds": n, "S_f1": mean(S.macro_f1), "C_f1": mean(C.macro_f1),
                     "C_recall": mean(C.recall), "C_fpr": mean(C.benign_fpr), "Bc_recall": mean(Bc.recall),
                     "Bc_fpr": mean(Bc.benign_fpr)}
                recs.append(r)
                body.append(f"{tex(ds)} & {c:g} & {METHOD_NAME.get(m, m)} & {ms(S.macro_f1)} & {ms(C.macro_f1)} & "
                            f"{ms(C.recall)} & {ms(C.benign_fpr)} & "
                            f"{ms(Bc.recall) if c > 0 else '--'} & {ms(Bc.benign_fpr) if c > 0 else '--'} \\\\")
        body.append(r"\midrule")
    body = body[:-1]
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    hdr = [r" & & & S rule & \multicolumn{3}{c}{C($\alpha$), reference $B$ verified} & \multicolumn{2}{c}{$B$ contaminated at $c$} \\",
           r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
           r"Dataset & $c$ & Method & Macro-F1 & Macro-F1 & Recall & FPR & Recall & FPR \\"]
    t1 = table(f"Attacks in the training window at rate $c$ (share of the training rows), $\\alpha={a:g}$. "
               "The autoencoder, the clusters, AURA's candidate detectors and every baseline are fitted on the "
               "contaminated rows; the references $A$ and $B$ stay verified benign unless stated. "
               f"Mean$\\pm$sd over {d.seed.nunique()} seed(s).",
               "tab:contamination", "lllcccccc", hdr, body)
    # panel b: B contaminated on the clean fit
    x0 = d[(d.contam_train == 0) & at & (d.ref.isin(["B", "B_contam"]))]
    body2, recs2 = [], []
    rates = sorted(x0.contam_ref.dropna().unique())
    for ds in dsort(x0.setting.unique()):
        for m in [m for m in ("AURA", "LUNAR", "IFOREST") if m in set(x0[x0.setting == ds].method)]:
            xm = x0[(x0.setting == ds) & (x0.method == m)]
            cells = []
            for r_ in rates:
                xr = xm[(xm.contam_ref - r_).abs() < 1e-9]
                cells.append(f"{ms(xr.recall)} / {ms(xr.benign_fpr)}")
                recs2.append({"dataset": ds, "method": m, "r": r_, "recall": mean(xr.recall), "fpr": mean(xr.benign_fpr)})
            body2.append(f"{tex(ds)} & {METHOD_NAME.get(m, m)} & " + " & ".join(cells) + r" \\")
    pd.DataFrame(recs2).to_csv(out_csv.replace(".csv", "_b.csv"), index=False)
    if not body2:
        return t1
    hdr2 = [r"Dataset & Method & " + " & ".join(f"$r={r_:g}$" for r_ in rates) + r" \\"]
    t2 = table(f"Clean training window, final reference $B$ contaminated: a share $r$ of $B$ is attack flows "
               f"(recall / realised benign FPR at $\\alpha={a:g}$). Attack flows in $B$ raise the $p$-values of every "
               "test flow, so the rule becomes conservative: the false-alarm bound still holds, recall is lost.",
               "tab:contamination_ref", "ll" + "c" * len(rates), hdr2, body2)
    return t1 + "\n\n" + t2


def s2(d, a, out_csv):
    if d is None:
        return ""
    at = is_alpha(d, a)
    body, recs = [], []
    for st in dsort(d.setting.unique()):
        x = d[d.setting == st]
        cells, vals = [], {}
        for o in ("learned", "fixed_plus1"):
            xo = x[x.orientation == o]
            hS = xo[(xo.test == "holdout") & (xo.rule == "S")].sort_values("seed")
            hC = xo[(xo.test == "holdout") & at.loc[xo.index] & (xo.ref == "B")].sort_values("seed")
            tC = xo[(xo.test == "test") & at.loc[xo.index] & (xo.ref == "B")]
            ninv = xo[(xo.test == "test") & (xo.rule == "S")][["inv_r", "inv_c", "inv_d", "inv_x"]].astype(float).sum(axis=1)
            vals[o] = hC.recall.values
            cells += [ms(hS.recall), ms(hC.recall), ms(tC.macro_f1)]
            recs.append({"setting": st, "orientation": o, "holdout_recall_S": mean(hS.recall),
                         "holdout_recall_C": mean(hC.recall), "test_f1_C": mean(tC.macro_f1),
                         "n_inverted": mean(ninv), "seeds": x.seed.nunique()})
        ninv = x[(x.orientation == "learned") & (x.test == "test") & (x.rule == "S")][["inv_r", "inv_c", "inv_d", "inv_x"]]
        inv_txt = ", ".join(k[-1] for k in ("inv_r", "inv_c", "inv_d", "inv_x") if ninv[k].astype(float).mean() > 0) or "none"
        p = wil2(vals["learned"], vals["fixed_plus1"]) if len(vals["learned"]) == len(vals["fixed_plus1"]) else np.nan
        ds, fam = st.split("/", 1)
        body.append(f"{tex(ds)} & {tex(fam)} & {tex(inv_txt)} & " + " & ".join(cells) +
                    f" & {'--' if not np.isfinite(p) else f'{p:.3f}'} \\\\")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    hdr = [r" & & Inverted & \multicolumn{3}{c}{Learned $\sigma_k$} & \multicolumn{3}{c}{$\sigma_k=+1$} & \\",
           r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
           r"Dataset & Held-out family & evidences & Rec.\ S & Rec.\ C & Test F1 C & Rec.\ S & Rec.\ C & Test F1 C & $p$ \\"]
    return table(f"Unseen-family hold-out with the learned sign orientations and with every orientation fixed to "
                 f"$+1$ (no supervised inversion). Rec.: recall on the held-out family; C: conformal rule at "
                 f"$\\alpha={a:g}$; Test F1: Macro-F1 on the in-distribution test window. Inverted evidences: those "
                 f"inverted in at least one seed ($r,c,d,x$). $p$: exact two-sided Wilcoxon on the paired hold-out "
                 f"recall under C. {d.seed.nunique()} seed(s).",
                 "tab:orientation", "lllcccccc c", hdr, body)


def s3(d, a, out_csv):
    if d is None:
        return ""
    at = is_alpha(d, a)
    body, recs = [], []
    order = ["release", "equal", "macro_f1", "roc_auc", "pr_auc"]
    for ds in dsort(d.setting.unique()):
        x = d[d.setting == ds]
        for sc in sorted(x.jscheme.unique(), key=lambda s: order.index(s) if s in order else 9):
            xs = x[x.jscheme == sc]
            S = xs[xs.rule == "S"]
            C = xs[at.loc[xs.index] & (xs.ref == "B")]
            sel = (S.discovery.astype(str) + " / " + S.raw_discovery.astype(str)).value_counts()
            top = f"{sel.index[0]} ({sel.iloc[0]}/{len(S)})" if len(sel) else "--"
            w = "/".join(f"{mean(S['w_' + k]):.2f}" for k in "rcdx")
            jw = xs.j_weights.iloc[0] if len(xs) else ""
            body.append(f"{tex(ds)} & {tex(sc)} ({jw}) & {tex(top)} & {w} & {ms(S.macro_f1)} & {ms(C.macro_f1)} & {ms(C.recall)} \\\\")
            recs.append({"dataset": ds, "scheme": sc, "j_weights": jw, "selection": top, "weights_rcdx": w,
                         "S_f1": mean(S.macro_f1), "C_f1": mean(C.macro_f1), "C_recall": mean(C.recall),
                         "seeds": xs.seed.nunique()})
        body.append(r"\midrule")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    hdr = [r"Dataset & $J$ scheme ($a/b/c/d$) & Latent / raw detector & $w_r/w_c/w_d/w_x$ & S Macro-F1 & C Macro-F1 & C Recall \\"]
    return table(f"Sensitivity to the weights of $J=a\\,\\mathrm{{MacroF1}}+b\\,\\mathrm{{ROC{{-}}AUC}}+c\\,"
                 f"\\mathrm{{PR{{-}}AUC}}+d\\,(1-\\mathrm{{DE}})$, which selects the detectors and the fusion "
                 f"weights on $V_{{sel}}$. Detector: most frequent choice (seeds choosing it / seeds). C: $\\alpha={a:g}$. "
                 f"{d.seed.nunique()} seed(s).", "tab:jweights", "llllccc", hdr, body[:-1])


def s4(d, a, out_csv, target="nn", feat_set="attacker"):
    if d is None:
        return ""
    at = is_alpha(d, a)
    x = d[((d.target == target) & (d.feat_set == feat_set)) | (d.lam == 0)]
    lams = sorted(x.lam.dropna().unique())
    body, recs = [], []
    for ds in dsort(x.setting.unique()):
        xd_ = x[x.setting == ds]
        for m in [m for m in ("AURA", "LUNAR", "IFOREST", "AE") if m in set(xd_.method)] + \
                 sorted(set(xd_.method) - {"AURA", "LUNAR", "IFOREST", "AE"}):
            for rule in ("C", "S"):
                xm = xd_[(xd_.method == m) & ((at.loc[xd_.index] & (xd_.ref == "B")) if rule == "C" else (xd_.rule == "S"))]
                cells = []
                for l in lams:
                    v = xm[(xm.lam - l).abs() < 1e-9].recall
                    cells.append(ms(v))
                    recs.append({"dataset": ds, "method": m, "rule": rule, "lam": l, "recall": mean(v)})
                nctrl = int(np.nanmax(xm.n_ctrl)) if xm.n_ctrl.notna().any() else 0
                body.append(f"{tex(ds)} ({nctrl}) & {METHOD_NAME.get(m, m)} & {rule if rule == 'S' else f'C({a:g})'} & "
                            + " & ".join(cells) + r" \\")
        body.append(r"\midrule")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    hdr = [r"Dataset (features moved) & Method & Rule & " + " & ".join(f"$\\lambda={l:g}$" for l in lams) + r" \\"]
    tgt = "the nearest benign training flow" if target == "nn" else "the centroid of the benign training flows of its cluster"
    fs = "the attacker-controllable features only" if feat_set == "attacker" else "every numeric feature"
    return table(f"Recall under feature-space mimicry: each test attack flow $x$ is replaced by $(1-\\lambda)x+\\lambda b$ "
                 f"with $b$ {tgt}, on {fs}; benign test flows are unchanged, so the realised FPR is that of "
                 f"$\\lambda=0$. The perturbation ignores whether the flow can be produced by a real protocol exchange "
                 f"(integer packet counts, consistent sizes and timings). {d.seed.nunique()} seed(s).",
                 "tab:evasion", "lll" + "c" * len(lams), hdr, body[:-1])


def s5(results_dir, tag, out_csv):
    p = os.path.join(results_dir, f"security_alarms_buckets{tag}.csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        print(f"[tables] {os.path.basename(p)} not found -- S5 skipped")
        return ""
    b = pd.read_csv(p)
    days = b[b.bucket_type == "day"]
    hours = b[b.bucket_type == "hour"]
    files = b[b.bucket_type == "file"]
    body, recs = [], []
    rule_name = {"AURA_C": "AURA-C", "AURA_C_recal": "AURA-C re-calibrated", "AURA_S": "AURA-S"}
    rule_rank = {"AURA_C": 0, "AURA_C_recal": 1, "AURA_S": 2}
    groups = sorted(days.groupby(["rule", days.alpha.fillna(-1)]), key=lambda kv: (rule_rank.get(kv[0][0], 9), -kv[0][1]))
    for (rule, alpha), g in groups:
        for day, gd in sorted(g.groupby("day"), key=lambda kv: DAYS.index(kv[0]) if kv[0] in DAYS else 9):
            hh = hours[(hours.rule == rule) & (hours.alpha.fillna(-1) == alpha) & (hours.day == day)]
            if len(hh):
                hh = hh.assign(ratio=hh.alarms_benign / hh.expected_benign_alarms.replace(0, np.nan))
                per_seed = hh.groupby("seed").agg(n_hours=("bucket", "nunique"), max_hour=("alarms_benign", "max"),
                                                  max_ratio=("ratio", "max"),
                                                  share_over2=("ratio", lambda r: float(np.mean(r > 2))))
                mr, so = per_seed.max_ratio.mean(), per_seed.share_over2.mean()
                htxt = (f"{per_seed.n_hours.mean():.0f} & {per_seed.max_hour.mean():.0f} & "
                        f"{'--' if not np.isfinite(mr) else f'{mr:.2f}'} & {'--' if alpha < 0 else f'{so:.2f}'}")
            else:
                per_seed = None
                htxt = "-- & -- & -- & --"
            a_txt = "--" if alpha < 0 else f"{alpha:g}"
            exp_txt = "--" if alpha < 0 else f"{gd.expected_benign_alarms.mean():.0f}"
            ratio = (gd.alarms_benign / gd.expected_benign_alarms).mean() if alpha >= 0 else np.nan
            body.append(f"{rule_name.get(rule, rule)} & {a_txt} & {day.capitalize()} & {gd.n_benign.mean():.0f} & "
                        f"{exp_txt} & {gd.alarms_benign.mean():.0f} & {'--' if not np.isfinite(ratio) else f'{ratio:.2f}'} & "
                        f"{gd.alarms.mean():.0f} & {htxt} \\\\")
            recs.append({"rule": rule, "alpha": None if alpha < 0 else alpha, "day": day, "n_benign": gd.n_benign.mean(),
                         "nominal": None if alpha < 0 else gd.expected_benign_alarms.mean(),
                         "benign_alarms": gd.alarms_benign.mean(), "ratio": ratio, "all_alarms": gd.alarms.mean(),
                         "hours": None if per_seed is None else per_seed.n_hours.mean(),
                         "max_hourly_benign_alarms": None if per_seed is None else per_seed.max_hour.mean(),
                         "max_hourly_ratio": None if per_seed is None else per_seed.max_ratio.mean(),
                         "share_hours_over_2x": None if per_seed is None else per_seed.share_over2.mean(),
                         "seeds": gd.seed.nunique()})
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    files.groupby(["rule", "alpha", "day", "bucket"])[["n_benign", "alarms_benign", "expected_benign_alarms", "alarms"]] \
        .mean().reset_index().to_csv(out_csv.replace(".csv", "_files.csv"), index=False)
    src = b.ts_source.iloc[0] if "ts_source" in b.columns and len(b) else "?"
    note = ("Per-hour columns from the flows' Timestamp column (CICIDS2017 TrafficLabelling files; the 12-hour clock "
            "without AM/PM read as working hours)." if len(hours) else
            "The per-day files carry no timestamps (MachineLearningCVE release), so counts are per day only; per-file "
            "(half-day) counts are in the CSV next to this table.")
    hdr = [r" & & & Benign & Nominal & Benign & & All & \multicolumn{4}{c}{Per hour} \\",
           r"\cmidrule(lr){9-12}",
           r"Rule & $\alpha$ & Day & flows & $\alpha n_0$ & alarms & Ratio & alarms & Hours & Max & Max ratio & $>2\times$ \\"]
    return table(f"Alarm budget per day in the day-ordered CICIDS2017 protocol (fit Monday-Tuesday, calibrate "
                 f"Wednesday). Nominal: $\\alpha$ times the benign flows of the day; Ratio: benign alarms / nominal; "
                 f"All alarms include true detections. Per hour: number of hours, largest hourly count of benign "
                 f"alarms, largest hourly ratio, share of hours above twice the nominal rate. Timestamps: {tex(src)}. "
                 f"Mean over {b.seed.nunique()} seed(s).", "tab:alarms_per_day", "llrrrrrrrrrr", hdr, body, notes=note)


def s6(d, a, out_csv, manifests_dir=None):
    if d is None:
        return ""
    at = is_alpha(d, a)
    a01 = is_alpha(d, 0.01)
    body, recs = [], []
    for st in dsort(d.setting.unique()):
        x = d[d.setting == st]
        ds, split = st.split("|")
        for m in ["AURA"] + sorted(set(x.method) - {"AURA"}, key=lambda m: ("LUNAR", "AE", "IFOREST", "ECOD_JOINT", "ECOD").index(m)
                                    if m in ("LUNAR", "AE", "IFOREST", "ECOD_JOINT", "ECOD") else 9):
            xm = x[x.method == m]
            S = xm[xm.rule == "S"]
            C = xm[at.loc[xm.index] & (xm.ref == "B")]
            C1 = xm[a01.loc[xm.index] & (xm.ref == "B")]
            body.append(f"{tex(ds)} & {tex(split)} & {METHOD_NAME.get(m, m)} & {ms(S.macro_f1)} & {ms(S.roc_auc)} & "
                        f"{ms(C.macro_f1)} & {ms(C.recall)} & {ms(C.benign_fpr)} & {ms(C1.macro_f1)} & {ms(C1.benign_fpr)} \\\\")
            recs.append({"dataset": ds, "split": split, "method": m, "S_f1": mean(S.macro_f1), "roc_auc": mean(S.roc_auc),
                         "C_f1": mean(C.macro_f1), "C_recall": mean(C.recall), "C_fpr": mean(C.benign_fpr),
                         "C01_f1": mean(C1.macro_f1), "C01_fpr": mean(C1.benign_fpr), "seeds": xm.seed.nunique()})
        body.append(r"\midrule")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    hdr = [r" & & & \multicolumn{2}{c}{S rule} & \multicolumn{3}{c}{C($\alpha=" + f"{a:g}" + r"$), ref.\ $B$} & \multicolumn{2}{c}{C(0.01)} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
           r"Dataset & Split & Method & Macro-F1 & ROC-AUC & Macro-F1 & Recall & FPR & Macro-F1 & FPR \\"]
    return table(f"Further IoT datasets (seeded sample, train-only preprocessing statistics) and host-disjoint "
                 f"splits (no source address in more than one of training, validation and test). Every detector "
                 f"is thresholded by the S rule and by the same conformal rule with AURA's reference $B$. "
                 f"ECOD scores validation and test rows in one call. {d.seed.nunique()} seed(s).",
                 "tab:extra_datasets", "lllccccccc", hdr, body[:-1])


def main():
    p = argparse.ArgumentParser(description="LaTeX tables S1-S6 for exp12_security.py")
    p.add_argument("--results_dir", default="results_v2/aura_v6")
    p.add_argument("--tag", default="")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--target", default="nn")
    p.add_argument("--feat_set", default="attacker")
    p.add_argument("--suffix", default="", help="appended to the output file names only (e.g. _all for --feat_set all)")
    a = p.parse_args()
    R, T = a.results_dir, a.tag
    X = T + a.suffix
    if not os.path.isdir(R):
        raise SystemExit(f"[tables] {R} does not exist (no exp12 results yet)")
    parts = [r"% generated by build_tables_v6_security.py -- needs \usepackage{booktabs}"]
    parts.append(s1(load(R, "contamination", T), a.alpha, os.path.join(R, f"s1_contamination{X}.csv")))
    parts.append(s2(load(R, "orientation", T), a.alpha, os.path.join(R, f"s2_orientation{X}.csv")))
    parts.append(s3(load(R, "jweights", T), a.alpha, os.path.join(R, f"s3_jweights{X}.csv")))
    parts.append(s4(load(R, "evasion", T), a.alpha, os.path.join(R, f"s4_evasion{X}.csv"), a.target, a.feat_set))
    parts.append(s5(R, T, os.path.join(R, f"s5_alarms{X}.csv")))
    parts.append(s6(load(R, "standard_extra", T), a.alpha, os.path.join(R, f"s6_extra{X}.csv")))
    out = os.path.join(R, f"tables_v6_security{X}.tex")
    tmp = out + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n\n".join(x for x in parts if x) + "\n")
    os.replace(tmp, out)
    print(f"[tables] wrote {out} ({sum(1 for x in parts[1:] if x)} table groups)")


if __name__ == "__main__":
    main()
