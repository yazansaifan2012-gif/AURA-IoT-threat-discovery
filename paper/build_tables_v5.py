"""AURA-V8 tables from per-seed CSVs (v5 AURA + v4 baselines, all with the exact threshold).
Nothing is tuned here; it aggregates and tests."""
import json, os, glob, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata

W = os.environ.get("AURA_RELEASE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V5 = f"{W}/results/aura_v5"; V4 = f"{W}/results/baselines_v4"
OUT = os.environ.get("AURA_TABLES", f"{W}/paper/tables"); os.makedirs(OUT, exist_ok=True)
DS = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
NUM = {}

def ms(x, d=3):
    return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"

def paired_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.all(d == 0): return 1.0
    try: return float(wilcoxon(d, zero_method="wilcox", alternative="greater").pvalue)
    except ValueError: return 1.0

# ------------------------------------------------------------------ load
v5 = pd.read_csv(f"{V5}/standard_per_seed.csv"); v5 = v5[v5.test == "test"].rename(columns={"setting": "dataset"})
ext = pd.read_csv(f"{V4}/ext_v4/comparison_extended_per_seed.csv")
main = pd.read_csv(f"{V4}/main_v4/comparison_per_seed.csv")
cal = pd.read_csv(f"{V5}/calibration_curve_per_seed.csv")
sel = pd.read_csv(f"{V5}/selection_per_seed.csv")
sens = pd.concat([pd.read_csv(f"{V5}/sens_v4/sensitivity_per_seed.csv"), pd.read_csv(f"{V5}/sens_v4_cicids/sensitivity_per_seed.csv")])
tmp_path = f"{V5}/temporal_per_seed.csv"
hold_files = sorted(glob.glob(f"{V5}/holdout_*_per_seed.csv"))

def pick(var, name):
    s = v5[v5.variant == var][["dataset", "seed", "macro_f1", "roc_auc", "pr_auc", "benign_fpr", "recall"]].copy(); s["method"] = name; return s
aura_s, aura_c = pick("V2_conf_S", "AURA-S"), pick("V2_conf_C05", "AURA-C")
base = pd.concat([main[main.method != "AURA"], ext])[["method", "dataset", "seed", "macro_f1", "roc_auc", "pr_auc"]]
base["method"] = base.method.replace({"GBDT-sup": "GBDT (supervised)", "AutoEncoder": "AE", "HST": "HS-Trees"})
allm = pd.concat([aura_s, aura_c, base], ignore_index=True)
ORDER = ["AURA-S", "AURA-C", "LUNAR", "AE", "DAGMM", "DeepSVDD", "IForest", "HS-Trees", "ECOD", "DIF", "GBDT (supervised)"]
UNSUP = [m for m in ORDER if m not in ("AURA-S", "AURA-C", "GBDT (supervised)")]

# ------------------------------------------------------------------ main table
rows, sig = [], {}
for ds in DS:
    g = allm[allm.dataset == ds]; a = g[g.method == "AURA-S"].sort_values("seed")
    means = g[g.method.isin(UNSUP)].groupby("method").macro_f1.mean(); best = means.idxmax()
    b = g[g.method == best].sort_values("seed")
    sig[ds] = dict(best=best, best_mean=float(means.max()), aura=float(a.macro_f1.mean()), p=paired_p(a.macro_f1.values, b.macro_f1.values),
                   p_roc=paired_p(a.roc_auc.values, b.roc_auc.values), wins=int((a.macro_f1.values > b.macro_f1.values).sum()),
                   delta=float(a.macro_f1.mean() - means.max()), delta_roc=float(a.roc_auc.mean() - b.roc_auc.mean()))
    for m in ORDER:
        s = g[g.method == m]
        if len(s): rows.append(dict(dataset=ds, method=m, f1=ms(s.macro_f1), roc=f"{s.roc_auc.mean():.3f}", pr=f"{s.pr_auc.mean():.3f}", f1m=s.macro_f1.mean(), rocm=s.roc_auc.mean(), prm=s.pr_auc.mean()))
T = pd.DataFrame(rows); NUM["main_sig"] = sig
# LUNAR pairing for every dataset (the strongest baseline overall)
NUM["vs_lunar"] = {}
for ds in DS:
    a = allm[(allm.dataset == ds) & (allm.method == "AURA-S")].sort_values("seed"); l = allm[(allm.dataset == ds) & (allm.method == "LUNAR")].sort_values("seed")
    NUM["vs_lunar"][ds] = dict(delta=float(a.macro_f1.mean() - l.macro_f1.mean()), wins=int((a.macro_f1.values > l.macro_f1.values).sum()), p=paired_p(a.macro_f1.values, l.macro_f1.values),
                              delta_roc=float(a.roc_auc.mean() - l.roc_auc.mean()), p_roc=paired_p(a.roc_auc.values, l.roc_auc.values))

def bold(T, col, ds, m):
    sub = T[(T.dataset == ds) & (T.method != "GBDT (supervised)")]
    return float(sub[sub.method == m][col].iloc[0]) >= sub[col].max() - 0.0005

with open(f"{OUT}/tab_main.tex", "w") as f:
    f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Detection performance on the four benchmarks (Macro-F1 as mean$\\pm$std over 10 seeds, ROC-AUC and PR-AUC as means; identical seeds, splits and threshold rule for every method). AURA-S uses the validation-selected operating point; AURA-C the label-free conformal rule at $\\alpha=0.05$. Bold marks the best score among the eight unsupervised baselines and the two AURA rules per dataset and metric, ties at three decimals included; the supervised GBDT row is a ceiling. $^{\\dagger}$: AURA-S exceeds the strongest unsupervised baseline on that dataset with one-sided paired Wilcoxon $p\\le0.01$ over the ten seeds.}\n"
            "\\label{tab:main}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "ccc" * 4 + "}\n\\toprule\n")
    f.write("& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in DS) + "\\\\\n" + " ".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(4)) + "\n")
    f.write("Method & " + " & ".join(["Macro-F1 & ROC-AUC & PR-AUC"] * 4) + "\\\\\n\\midrule\n")
    for m in ORDER:
        if m == "GBDT (supervised)": f.write("\\midrule\n")
        cells = []
        for ds in DS:
            r = T[(T.dataset == ds) & (T.method == m)].iloc[0]
            for col, mcol in (("f1", "f1m"), ("roc", "rocm"), ("pr", "prm")):
                txt = r[col]
                if m != "GBDT (supervised)" and bold(T, mcol, ds, m): txt = "\\textbf{" + txt + "}"
                if col == "f1" and m == "AURA-S" and sig[ds]["p"] <= 0.01: txt += "$^{\\dagger}$"
                cells.append(txt)
        label = {"AURA-S": "AURA-S (ours)", "AURA-C": "AURA-C (ours, $\\alpha$=0.05)"}.get(m, m)
        f.write(label + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")

# ------------------------------------------------------------------ summary with explicit tie rule (average ranks of per-dataset means, ties share the mean rank)
summ = allm.groupby(["method", "dataset"])[["macro_f1", "roc_auc", "pr_auc"]].mean().groupby("method").mean()
NUM["mean_over_datasets"] = summ.round(4).to_dict("index")
piv = allm.groupby(["method", "dataset"]).macro_f1.mean().unstack("dataset").loc[[m for m in ORDER if m != "GBDT (supervised)"]]
ranks = piv.apply(lambda col: pd.Series(rankdata(-col.round(3).values, method="average"), index=col.index))
avg_rank = ranks.mean(axis=1); NUM["avg_rank"] = avg_rank.round(2).to_dict()
worst = piv.min(axis=1); NUM["worst"] = worst.round(4).to_dict()
with open(f"{OUT}/tab_summary.tex", "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Cross-dataset summary: mean of the per-dataset means, lowest per-dataset Macro-F1, and average rank by Macro-F1 over the ten detectors, the eight unsupervised baselines and the two AURA rules (ranks computed on values rounded to three decimals; tied methods share the mean of the ranks they span).}\n"
            "\\label{tab:summary}\n\\begin{tabular}{lccccc}\n\\toprule\nMethod & Macro-F1 & ROC-AUC & PR-AUC & Worst dataset & Avg.\\ rank\\\\\n\\midrule\n")
    for m in [m for m in ORDER if m != "GBDT (supervised)"]:
        f.write(f"{m} & {summ.loc[m,'macro_f1']:.3f} & {summ.loc[m,'roc_auc']:.3f} & {summ.loc[m,'pr_auc']:.3f} & {worst[m]:.3f} & {avg_rank[m]:.2f}\\\\\n")
    f.write("\\midrule\nGBDT (supervised ceiling) & " + " & ".join(f"{summ.loc['GBDT (supervised)',c]:.3f}" for c in ["macro_f1", "roc_auc", "pr_auc"]) + f" & {piv.loc['LUNAR'].min() if False else allm[allm.method=='GBDT (supervised)'].groupby('dataset').macro_f1.mean().min():.3f} & --\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ------------------------------------------------------------------ ablation (per-dataset Wilcoxon, n=10)
ABL = [("V2_conf_S", "Full AURA-S (four evidences, Fisher sum)"),
       ("V2_wo_x_S", "\\quad w/o raw-view discovery (latent-only, three evidences)"),
       ("V2_wo_d_S", "\\quad w/o latent-view discovery"),
       ("V2_wo_r_S", "\\quad w/o reconstruction evidence"),
       ("V2_wo_c_S", "\\quad w/o cluster-distance evidence"),
       ("V2_best_single_S", "\\quad best single evidence (val.-chosen)"),
       ("V2_equal_S", "\\quad equal weights (plain Fisher combination)"),
       ("V2_stouffer_S", "\\quad Stouffer combination instead of Fisher sum"),
       ("V1_comp", "\\quad percentile space instead of conformal space"),
       ("V0_B3", "\\quad previous three-signal fusion (percentile, F1-only weights)")]
full = {ds: v5[(v5.variant == "V2_conf_S") & (v5.dataset == ds)].sort_values("seed").macro_f1.values for ds in DS}
NUM["ablation"] = {}
with open(f"{OUT}/tab_ablation.tex", "w") as f:
    f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Ablation of AURA-S (Macro-F1, mean$\\pm$std over the same 10 seeds). Every variant re-runs the validation search for its own weights and threshold on the same trained representation. $^{*}$ marks a per-dataset one-sided paired Wilcoxon test ($n=10$) in which the full model is better at $p\\le0.05$; the last column is the mean over datasets and its difference from the full model.}\n"
            "\\label{tab:ablation}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccccc}\n\\toprule\nVariant & " + " & ".join(DS) + " & Mean ($\\Delta$)\\\\\n\\midrule\n")
    full_mean = None
    for var, lab in ABL:
        cells, means, ps = [], [], {}
        for ds in DS:
            s = v5[(v5.variant == var) & (v5.dataset == ds)].sort_values("seed")
            p = paired_p(full[ds], s.macro_f1.values) if var != "V2_conf_S" else 1.0
            ps[ds] = p
            cells.append(f"{s.macro_f1.mean():.3f}$\\pm${s.macro_f1.std(ddof=1):.3f}" + ("$^{*}$" if p <= 0.05 else ""))
            means.append(s.macro_f1.mean())
        mean = float(np.mean(means)); full_mean = full_mean or mean
        NUM["ablation"][var] = dict(per={ds: round(m, 4) for ds, m in zip(DS, means)}, mean=round(mean, 4), p=ps)
        f.write(f"{lab} & " + " & ".join(cells) + f" & {mean:.3f}" + ("" if var == "V2_conf_S" else f" ({mean-full_mean:+.3f})") + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")

# ------------------------------------------------------------------ selection frequency + weights
with open(f"{OUT}/tab_selection.tex", "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\\footnotesize\n"
            "\\caption{What the validation search chose (10 seeds): the latent-view and raw-view detectors, the cluster count, and the mean fusion weights of the four evidences (reconstruction $w_r$, cluster distance $w_c$, latent discovery $w_d$, raw discovery $w_x$).}\n"
            "\\label{tab:selection}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lllcc}\n\\toprule\nDataset & Latent view (seeds) & Raw view (seeds) & $K$ range (mode) & $w_r$ / $w_c$ / $w_d$ / $w_x$\\\\\n\\midrule\n")
    NUM["selection"] = {}
    for ds in DS:
        s = sel[sel.setting == ds]
        lat = ", ".join(f"{k} ({v})" for k, v in s.discovery.value_counts().items()).replace("hybrid_gmm_lof", "GMM+LOF").replace("hybrid_gmm_knn", "GMM+kNN").replace("knn", "kNN").replace("lof", "LOF").replace("gmm", "GMM").replace("lunar", "LUNAR")
        raw = ", ".join(f"{k} ({v})" for k, v in s.raw_discovery.value_counts().items()).replace("lunar_raw", "LUNAR").replace("knn_raw", "kNN").replace("iforest_raw", "IForest")
        vc = s.k_clusters.value_counts().sort_index(); ks = f"{int(vc.index.min())}--{int(vc.index.max())} (mode {int(vc.idxmax())})"
        w = s[["w_r", "w_c", "w_d", "w_x"]].mean()
        NUM["selection"][ds] = dict(latent=s.discovery.value_counts().to_dict(), raw=s.raw_discovery.value_counts().to_dict(), w=w.round(2).to_dict(), n_ref=int(s.n_ref_A.iloc[0]))
        f.write(f"{ds} & {lat} & {raw} & {ks} & {w.w_r:.2f} / {w.w_c:.2f} / {w.w_d:.2f} / {w.w_x:.2f}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")

# ------------------------------------------------------------------ operating rules
with open(f"{OUT}/tab_operating.tex", "w") as f:
    f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Operating rules on the same fused statistic (10 seeds). AURA-S picks the threshold that maximises Macro-F1 on the labelled validation window; AURA-C uses no attack labels and alarms when the conformal $p$-value falls below $\\alpha$. Benign FPR is the realised false-alarm rate on benign test flows; the oracle row is the Macro-F1 of a test-chosen threshold and is a diagnostic bound only. ECOD under both rules is shown for reference.}\n"
            "\\label{tab:operating}\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{ll" + "ccc" * 4 + "}\n\\toprule\n")
    f.write("& & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in DS) + "\\\\\n" + " ".join(f"\\cmidrule(lr){{{3+3*i}-{5+3*i}}}" for i in range(4)) + "\n")
    f.write("Model & Rule & " + " & ".join(["Macro-F1 & Recall & Benign FPR"] * 4) + "\\\\\n\\midrule\n")
    NUM["operating"] = {}
    for var, lab in [("V2_conf_S", "AURA & S (val.\\ Macro-F1)"), ("V2_conf_C05", "AURA & C, $\\alpha$=0.05"), ("V2_conf_C01", "AURA & C, $\\alpha$=0.01"), ("ECOD_S", "ECOD & S"), ("ECOD_C05", "ECOD & C, $\\alpha$=0.05")]:
        cells = []; NUM["operating"][var] = {}
        for ds in DS:
            s = v5[(v5.variant == var) & (v5.dataset == ds)]
            cells += [f"{s.macro_f1.mean():.3f}", f"{s.recall.mean():.3f}", f"{s.benign_fpr.mean():.3f}"]
            NUM["operating"][var][ds] = dict(f1=round(float(s.macro_f1.mean()), 4), rec=round(float(s.recall.mean()), 4), fpr=round(float(s.benign_fpr.mean()), 4))
        f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\midrule\nAURA & oracle threshold (diagnostic) & " + " & ".join(f"{v5[(v5.variant=='V2_conf_S')&(v5.dataset==ds)].oracle_macro_f1.mean():.3f} & -- & --" for ds in DS) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
NUM["oracle"] = {ds: round(float(v5[(v5.variant == "V2_conf_S") & (v5.dataset == ds)].oracle_macro_f1.mean()), 4) for ds in DS}

# ------------------------------------------------------------------ calibration curve
c = cal[cal.test == "test"].groupby(["setting", "alpha"])[["fpr", "recall"]].mean().unstack("alpha")
NUM["calibration"] = {ds: {str(a): [round(float(c.loc[ds, ("fpr", a)]), 4), round(float(c.loc[ds, ("recall", a)]), 3)] for a in sorted(cal.alpha.unique())} for ds in DS}
with open(f"{OUT}/tab_calibration.tex", "w") as f:
    al = sorted(cal.alpha.unique())
    f.write("\\begin{table}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Calibration of the AURA-C rule: realised benign false-alarm rate (and attack recall) on the test split as the nominal level $\\alpha$ varies, mean over 10 seeds. The benign reference holds $|B|$ flows per dataset, so levels below $1/(|B|+1)$ cannot be resolved.}\n"
            "\\label{tab:calibration}\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lr" + "c" * len(al) + "}\n\\toprule\nDataset & $|B|$ & " + " & ".join(f"$\\alpha$={a:g}" for a in al) + "\\\\\n\\midrule\n")
    for ds in DS:
        nb = int(sel[sel.setting == ds].n_ref_B.iloc[0])
        f.write(f"{ds} & {nb:,} & " + " & ".join(f"{c.loc[ds,('fpr',a)]:.3f} ({c.loc[ds,('recall',a)]:.2f})" for a in al) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ------------------------------------------------------------------ sensitivity
sv = sens.pivot_table(index=["factor", "tag"], columns="dataset", values="macro_f1", aggfunc="mean")
with open(f"{OUT}/tab_sensitivity.tex", "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\\footnotesize\n"
            "\\caption{Sensitivity to the two representation settings (Macro-F1; mean over 3 seeds on the IoT datasets, 1 seed on CICIDS2017). The sweep retrains the full pipeline for each value with the exact threshold rule; defaults are marked with an asterisk. The sweep script runs the original three-signal pipeline, so its default rows match the previous-fusion row of the ablation rather than the headline AURA-S numbers.}\n"
            "\\label{tab:sensitivity}\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llcccc}\n\\toprule\nSetting & Value & " + " & ".join(DS) + "\\\\\n\\midrule\n")
    for fac, name, vals in [("latent_dim", "Latent dimension", [("latent_dim=8", "8"), ("latent_dim=16", "16$^{*}$"), ("latent_dim=32", "32")]),
                            ("k_clusters", "Clusters $K$", [("k_clusters=2", "2"), ("k_clusters=4", "4"), ("k_clusters=8", "8"), ("k_clusters=adaptive", "silhouette + purity (default)$^{*}$")])]:
        for i, (tag, lab) in enumerate(vals):
            f.write(f"{name if i == 0 else ''} & {lab} & " + " & ".join(f"{sv.loc[(fac, tag), ds]:.3f}" for ds in DS) + "\\\\\n")
        if fac == "latent_dim": f.write("\\addlinespace\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
NUM["sensitivity"] = {f"{a}|{b}": {ds: round(float(sv.loc[(a, b), ds]), 4) for ds in DS} for a, b in sv.index}

# ------------------------------------------------------------------ temporal and holdout (v5 files when present)
if os.path.exists(tmp_path):
    tmp = pd.read_csv(tmp_path)
    TV = [("V2_conf_S", "AURA-S (Wed.\\ threshold)"), ("V2_conf_C05", "AURA-C $\\alpha$=0.05 (Wed.\\ calibration)"), ("V2_conf_C05_recal_unlabelled", "AURA-C $\\alpha$=0.05, label-free recal.\\ on Thu."),
          ("DAGMM_S", "DAGMM (Wed.\\ threshold)"), ("DAGMM_C05", "DAGMM $\\alpha$=0.05"), ("DAGMM_C05_recal_unlabelled", "DAGMM $\\alpha$=0.05, label-free recal."),
          ("ECOD_S", "ECOD (Wed.\\ threshold)"), ("ECOD_C05_recal_unlabelled", "ECOD $\\alpha$=0.05, label-free recal.")]
    NUM["temporal"] = {}
    with open(f"{OUT}/tab_temporal.tex", "w") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
                "\\caption{Day-ordered protocol on CICIDS2017 (mean$\\pm$std over 5 seeds): fit on Monday and Tuesday benign traffic, calibrate on Wednesday, test on Thursday and Friday without refitting. Label-free re-calibration rebuilds only the conformal reference from unlabelled Thursday traffic before scoring Friday. Oracle is the Macro-F1 of a test-chosen threshold on that day (diagnostic).}\n"
                "\\label{tab:temporal}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
                "& \\multicolumn{4}{c}{Thursday (web attacks, infiltration)} & \\multicolumn{4}{c}{Friday (botnet, port scan, DDoS)}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
                "Model / rule & Macro-F1 & ROC-AUC & Benign FPR & Oracle & Macro-F1 & ROC-AUC & Benign FPR & Oracle\\\\\n\\midrule\n")
        for var, lab in TV:
            c_ = []; rec = {}
            for day in ("thursday", "friday"):
                s = tmp[(tmp.variant == var) & (tmp.test == day)]
                if len(s):
                    c_ += [ms(s.macro_f1), f"{s.roc_auc.mean():.3f}", f"{s.benign_fpr.mean():.3f}", f"{s.oracle_macro_f1.mean():.3f}"]
                    rec[day] = dict(f1=round(float(s.macro_f1.mean()), 4), roc=round(float(s.roc_auc.mean()), 4), fpr=round(float(s.benign_fpr.mean()), 4), oracle=round(float(s.oracle_macro_f1.mean()), 4), pr=round(float(s.pr_auc.mean()), 4))
                else: c_ += ["--"] * 4
            NUM["temporal"][var] = rec
            f.write(lab + " & " + " & ".join(c_) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
if hold_files:
    HOLD = [("CICIoT2023_mirai", "CICIoT2023", "Mirai (3 variants)", 4447), ("CICIoT2023_ddos", "CICIoT2023", "DDoS (12 variants)", 58361), ("CICIoT2023_recon", "CICIoT2023", "Reconnaissance (3 variants)", 549),
            ("Edge-IIoT_backdoor", "Edge-IIoT", "Backdoor", 10195), ("Edge-IIoT_ransomware", "Edge-IIoT", "Ransomware", 10925), ("TON-IoT_backdoor", "TON-IoT", "Backdoor", 20000), ("TON-IoT_ransomware", "TON-IoT", "Ransomware", 20000)]
    NUM["holdout"] = {}
    with open(f"{OUT}/tab_holdout.tex", "w") as f:
        f.write("\\begin{table*}[!t]\n\\centering\\footnotesize\n"
                "\\caption{Unseen-family evaluation (10 seeds). Every row of the held-out family is removed before splitting, the model is built on the remaining data exactly as in the standard protocol, and the removed rows are then scored as one attack-only window with the frozen model. Recall is measured on that window; the benign false-alarm rate (FPR) and Macro-F1 beside it are measured on the ordinary test split of the same run (remaining families plus benign) at the same threshold, so each recall is read at a known false-alarm rate.}\n"
                "\\label{tab:holdout}\n\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{llrcccccc}\n\\toprule\n"
                " & & & \\multicolumn{3}{c}{AURA-S} & \\multicolumn{3}{c}{AURA-C ($\\alpha=0.05$)}\\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
                "Dataset & Held-out family & Rows & Recall & Test FPR & Test Macro-F1 & Recall & Test FPR & Test Macro-F1\\\\\n\\midrule\n")
        for key, ds, lab, n in HOLD:
            p = f"{V5}/holdout_{key}_per_seed.csv"
            if not os.path.exists(p): continue
            d = pd.read_csv(p)
            hs = d[(d.test == "holdout") & (d.variant == "V2_conf_S")]; hc = d[(d.test == "holdout") & (d.variant == "V2_conf_C05")]
            ts = d[(d.test == "test") & (d.variant == "V2_conf_S")]; tc = d[(d.test == "test") & (d.variant == "V2_conf_C05")]
            rs, rc = hs.recall, hc.recall
            NUM["holdout"][key] = dict(recall_s=round(float(rs.mean()), 4), std=round(float(rs.std(ddof=1)), 4), recall_c=round(float(rc.mean()), 4),
                                       test_f1=round(float(ts.macro_f1.mean()), 4), test_fpr_s=round(float(ts.benign_fpr.mean()), 4),
                                       test_f1_c=round(float(tc.macro_f1.mean()), 4), test_fpr_c=round(float(tc.benign_fpr.mean()), 4),
                                       per_seed=[round(float(x), 3) for x in rs], recall_wo_x=round(float(d[(d.test == "holdout") & (d.variant == "V2_wo_x_S")].recall.mean()), 4),
                                       recall_best_single=round(float(d[(d.test == "holdout") & (d.variant == "V2_best_single_S")].recall.mean()), 4))
            f.write(f"{ds} & {lab} & {n:,} & {ms(rs)} & {ts.benign_fpr.mean():.3f} & {ts.macro_f1.mean():.3f} & {ms(rc)} & {tc.benign_fpr.mean():.3f} & {tc.macro_f1.mean():.3f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")

json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1)
print(json.dumps({k: NUM[k] for k in ["main_sig", "vs_lunar", "avg_rank", "worst"]}, indent=1))
print(json.dumps(NUM["mean_over_datasets"], indent=1))
print(json.dumps({k: (v["mean"], {d: round(p, 4) for d, p in v["p"].items()}) for k, v in NUM["ablation"].items()}, indent=1))
print("oracle", NUM["oracle"]); print("sel", json.dumps(NUM["selection"], indent=1))
