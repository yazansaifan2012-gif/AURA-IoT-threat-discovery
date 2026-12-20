"""v6_numbers.py -- numbers for the AURA v6 manuscript revision that are not in results_v6/summary.

Reads only the per-seed files in results_v6/aura_v6 and writes v6_numbers.txt next to this script.
Tests: one-sided exact paired Wilcoxon signed-rank over seeds (zero differences dropped),
Holm over the four datasets of one comparison, as in the paper.
"""
import os, sys, io
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "results", "per_run")
OUT = os.path.join(HERE, "..", "results", "paper_numbers_output.txt")
DS = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
buf = io.StringIO()
def P(*a):
    print(*a, file=buf)

def holm(ps):
    ps = np.asarray(ps, float); idx = [i for i in range(len(ps)) if np.isfinite(ps[i])]
    out = np.full(len(ps), np.nan); m = len(idx)
    order = sorted(idx, key=lambda i: ps[i]); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out

def wtest(a, b, alt="greater"):
    """paired test of a vs b over aligned seeds; returns mean diff, wins, ties, losses, p."""
    d = np.asarray(a) - np.asarray(b)
    w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum()); t = len(d) - w - l
    dn = d[np.abs(d) > 1e-12]
    if len(dn) == 0:
        p = 1.0
    else:
        p = wilcoxon(dn, alternative=alt, method="exact").pvalue
    return d.mean(), w, t, l, p

def comp(name, A, B, alt="greater"):
    """A, B: dict dataset -> Series indexed by seed."""
    rows = []
    for ds in DS:
        if ds not in A or ds not in B or A[ds] is None or B[ds] is None or len(A[ds]) == 0 or len(B[ds]) == 0:
            rows.append((ds, np.nan, 0, 0, 0, np.nan)); continue
        s = A[ds].index.intersection(B[ds].index)
        rows.append((ds,) + wtest(A[ds].loc[s].values, B[ds].loc[s].values, alt))
    ph = holm([r[5] for r in rows])
    P(f"-- {name} ({alt})")
    for r, h in zip(rows, ph):
        P(f"   {r[0]:11s} diff {r[1]:+.4f}  W/T/L {r[2]}/{r[3]}/{r[4]}  p {r[5]:.4f}  Holm {h:.4f}")

# ---------------------------------------------------------------- load
mv = pd.read_csv(f"{ROOT}/model_variants_per_seed.csv")
mv = mv[mv.test == "test"]
cb = pd.concat([pd.read_csv(f"{ROOT}/conformal_baselines_per_seed.csv"),
                pd.read_csv(f"{ROOT}/conformal_baselines_per_seed_ae.csv")], ignore_index=True)
cb = cb[cb.test == "test"]

def mvs(variant, col="macro_f1"):
    out = {}
    for ds in DS:
        x = mv[(mv.setting == ds) & (mv.variant == variant)].set_index("seed")[col]
        out[ds] = x.sort_index() if len(x) else None
    return out

def cbs(variant, col="macro_f1"):
    out = {}
    for ds in DS:
        x = cb[(cb.setting == ds) & (cb.variant == variant)].drop_duplicates("seed").set_index("seed")[col]
        out[ds] = x.sort_index() if len(x) else None
    return out

def row(name, d, fmt="{:.3f}", std=False):
    vals = []; s = f"{name:34s}"
    for ds in DS:
        x = d[ds]
        if x is None: s += "      --      "; continue
        vals.append(x.mean())
        s += ("  " + fmt.format(x.mean()) + (f"+-{x.std(ddof=1):.3f}" if std else "")).ljust(14)
    if len(vals) == 4: s += f"  mean {np.mean(vals):.3f}"
    elif vals: s += f"  mean({len(vals)}) {np.mean(vals):.3f}"
    P(s)

# ---------------------------------------------------------------- 1. same conformal rule
P("=" * 100); P("1. All detectors under the same conformal rule, alpha = 0.05 (split 42, 10 seeds)")
P("columns: " + ", ".join(DS))
DEF_S, DEF_C05, DEF_C01, DEF_C10 = "V3_smooth_stouffer_S", "V3_smooth_stouffer_C05", "V3_smooth_stouffer_C01", "V3_smooth_stouffer_C10"
MON = "V3_mondrian_stouffer_C05"
for col in ["macro_f1", "benign_fpr", "recall"]:
    P(f"[{col}]")
    row("AURA-C Stouffer smoothed (default)", mvs(DEF_C05, col), std=(col == "macro_f1"))
    row("AURA-CM Mondrian Stouffer", mvs(MON, col), std=(col == "macro_f1"))
    row("AURA-C v5 release (Fisher, clipped)", mvs("V3_det_clipped_C05", col), std=(col == "macro_f1"))
    row("AURA-C Fisher smoothed", mvs("V3_smooth_C05", col))
    for b in ["LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT"]:
        for ref in ["B", "AB"]:
            row(f"{b} ref {ref}", cbs(f"{b}_C05_{ref}", col), std=(col == "macro_f1"))
# FPR per-seed range
P("[per-seed benign FPR range at alpha=0.05, default]")
for ds in DS:
    x = mvs(DEF_C05, "benign_fpr")[ds]; P(f"   {ds:11s} min {x.min():.3f} max {x.max():.3f} mean {x.mean():.3f}")
P("[per-seed benign FPR range at alpha=0.05, Fisher smoothed]")
for ds in DS:
    x = mvs("V3_smooth_C05", "benign_fpr")[ds]; P(f"   {ds:11s} min {x.min():.3f} max {x.max():.3f} mean {x.mean():.3f}")
P("[per-seed benign FPR range at alpha=0.05, baselines ref B / AB]")
for b in ["LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT"]:
    for ref in ["B", "AB"]:
        xs = cbs(f"{b}_C05_{ref}", "benign_fpr")
        P(f"   {b} {ref}: " + "; ".join(f"{ds} {xs[ds].min():.3f}-{xs[ds].max():.3f}" for ds in DS if xs[ds] is not None))
# mean FPR range over all detectors
P("tests: default AURA-C (Stouffer smoothed) better than ...")
A = mvs(DEF_C05)
for b in ["LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT"]:
    for ref in ["B", "AB"]:
        comp(f"AURA-C vs {b} ref {ref}", A, cbs(f"{b}_C05_{ref}"))
comp("AURA-CM vs LUNAR ref B", mvs(MON), cbs("LUNAR_C05_B"))
comp("AURA-CM vs LUNAR ref AB", mvs(MON), cbs("LUNAR_C05_AB"))
comp("AURA-CM vs AURA-C pooled Stouffer", mvs(MON), A)
comp("AURA-CM vs AURA-C pooled Stouffer (two-sided)", mvs(MON), A, alt="two-sided")
comp("LUNAR ref AB better than AURA-C", cbs("LUNAR_C05_AB"), A)
P("Mondrian categories (default model, alpha 0.05):")
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == MON)]
    P(f"   {ds:11s} n_categories {x.n_categories.min()}-{x.n_categories.max()} mean {x.n_categories.mean():.1f};"
      f" frac_test_merged {x.frac_test_merged.mean():.3f}; cat_fpr_maxdev {x.cat_fpr_maxdev.mean():.3f}"
      f" (pooled {mv[(mv.setting==ds)&(mv.variant==DEF_C05)].cat_fpr_maxdev.mean():.3f})")

# ---------------------------------------------------------------- 2. S rule
P("=" * 100); P("2. S rule (validation threshold)")
for col in ["macro_f1", "roc_auc", "pr_auc", "benign_fpr", "recall"]:
    P(f"[{col}]")
    row("AURA-S Stouffer smoothed (default)", mvs(DEF_S, col), std=(col == "macro_f1"))
    row("AURA-S Fisher release", mvs("V3_det_clipped_S", col), std=(col == "macro_f1"))
    for b in ["LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT"]:
        row(f"{b} S", cbs(f"{b}_S", col), std=(col == "macro_f1"))
comp("AURA-S default vs LUNAR S (macro_f1)", mvs(DEF_S), cbs("LUNAR_S"))
comp("AURA-S default vs LUNAR S (two-sided)", mvs(DEF_S), cbs("LUNAR_S"), alt="two-sided")
comp("AURA-S default vs LUNAR S (roc_auc)", mvs(DEF_S, "roc_auc"), cbs("LUNAR_S", "roc_auc"))
comp("AURA-S default vs AURA-C default (cost of bound)", mvs(DEF_S), A)
P("oracle macro-F1 of default:"); row("oracle", mvs(DEF_S, "oracle_macro_f1"))
P("[default model, macro_f1 / recall / fpr at C01, C05, C10]")
for v in [DEF_C10, DEF_C05, DEF_C01]:
    for col in ["macro_f1", "recall", "benign_fpr"]:
        row(f"{v} {col}", mvs(v, col))
P("[release Fisher clipped C01 / C10]")
for v in ["V3_det_clipped_C01", "V3_det_clipped_C10", "V3_smooth_C01"]:
    for col in ["macro_f1", "recall", "benign_fpr"]:
        row(f"{v} {col}", mvs(v, col))
P("CICIoT2023 at alpha 0.01: number of seeds with zero alarms (alarm_rate == 0)")
for v in ["V3_det_clipped_C01", "V3_smooth_C01", DEF_C01, "V3_det_clipped_C05", DEF_C05]:
    x = mv[(mv.setting == "CICIoT2023") & (mv.variant == v)]
    P(f"   {v:28s} zero-alarm seeds {(x.alarm_rate == 0).sum()} / {len(x)}; n_unique_pT mean {x.n_unique_pT.mean():.0f}; n_test {x.n_test.iloc[0]}")

# ---------------------------------------------------------------- 3. fusion rules vs default
P("=" * 100); P("3. Fusion rules under the bound (C05), tests: default (learned Stouffer, smoothed) better than rule")
RULES = [("V3_smooth_C05", "learned Fisher (smoothed)"), ("V3_det_clipped_C05", "learned Fisher release p"),
         ("V3_fuse_cauchy_learned_C05", "learned Cauchy"), ("V3_fuse_minp_learned_C05", "weighted min (MCDE)"),
         ("V3_fuse_minp_C05", "min-p four (CoFIDS gen.)"), ("V3_fuse_minp_dx_C05", "min-p d,x (CoFIDS)"),
         ("V3_fuse_stouffer_C05", "equal Stouffer"), ("V3_fuse_fisher_eq_C05", "equal Fisher"),
         ("V3_fuse_cauchy_C05", "equal Cauchy"), ("V3_wo_r_stouffer_C05", "w/o reconstruction (Stouffer)"),
         ("V3_best_single_C05", "best single evidence")]
P("[macro_f1 C05]"); row("default learned Stouffer", A)
for v, n in RULES: row(n, mvs(v))
P("[macro_f1 S]"); row("default learned Stouffer", mvs(DEF_S))
for v, n in RULES: row(n, mvs(v.replace("_C05", "_S")))
P("[macro_f1 C01]"); row("default learned Stouffer", mvs(DEF_C01))
for v, n in RULES: row(n, mvs(v.replace("_C05", "_C01")))
for v, n in RULES:
    comp(f"default vs {n}", A, mvs(v))
comp("default vs learned Fisher smoothed (two-sided)", A, mvs("V3_smooth_C05"), alt="two-sided")
comp("default vs w/o r (two-sided)", A, mvs("V3_wo_r_stouffer_C05"), alt="two-sided")
comp("default S vs learned Fisher S (two-sided)", mvs(DEF_S), mvs("V3_smooth_S"), alt="two-sided")
comp("default S vs w/o r S (two-sided)", mvs(DEF_S), mvs("V3_wo_r_stouffer_S"), alt="two-sided")
P("reverse direction: rule better than default (two-sided), any Holm <= 0.05?")
for v, n in RULES:
    comp(f"{n} vs default (two-sided)", mvs(v), A, alt="two-sided")
P(f"sd sqrt(a(1-a)/(m+2)) for m=2500: {np.sqrt(.05*.95/2502):.4f}")

P("weights of default (mean w_r/w_c/w_d/w_x) and zero-w_r count:")
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == DEF_C05)]
    P(f"   {ds:11s} {x.w_r.mean():.2f}/{x.w_c.mean():.2f}/{x.w_d.mean():.2f}/{x.w_x.mean():.2f}  w_r==0 in {(x.w_r == 0).sum()}/{len(x)}"
      f"  latent {x.discovery.value_counts().to_dict()} raw {x.raw_discovery.value_counts().to_dict()} K {sorted(x.k_clusters.unique())}")

# ---------------------------------------------------------------- 4. AURA-U
P("=" * 100); P("4. AURA-U (selection without attack labels), Stouffer and Fisher")
for v, n in [(DEF_S, "AURA-S"), ("V3_U_stouffer_S", "AURA-U S stouffer"), ("V3_U_S", "AURA-U S fisher"),
             (DEF_C05, "AURA-C"), ("V3_U_stouffer_C05", "AURA-U C05 stouffer"), ("V3_smooth_C05", "AURA-C fisher"), ("V3_U_C05", "AURA-U C05 fisher")]:
    row(n, mvs(v))
row("AURA-U stouffer FPR C05", mvs("V3_U_stouffer_C05", "benign_fpr"))
comp("AURA (Stouffer) vs AURA-U Stouffer, C05 (two-sided)", A, mvs("V3_U_stouffer_C05"), alt="two-sided")
comp("AURA (Stouffer) vs AURA-U Stouffer, S (two-sided)", mvs(DEF_S), mvs("V3_U_stouffer_S"), alt="two-sided")
comp("AURA-U Stouffer C05 vs LUNAR ref B", mvs("V3_U_stouffer_C05"), cbs("LUNAR_C05_B"))
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == "V3_U_stouffer_C05")]
    P(f"   {ds:11s} same_selection_as_labelled {x.same_selection_as_labelled.sum()}/{len(x)}; K {sorted(x.k_clusters.unique())}")

# ---------------------------------------------------------------- 5. partitions
P("=" * 100); P("5. Partitions (train-only preprocessing; split seeds 42,101,202,303,404 x seeds 0,1)")
pp = pd.concat([pd.read_csv(f"{ROOT}/partitions_per_run.csv"), pd.read_csv(f"{ROOT}/partitions_per_run_cicids.csv")], ignore_index=True)
pp = pp[pp.test == "test"]
P("split seeds per dataset: " + str(pp.groupby("setting").split_seed.unique().to_dict()))
def pps(variant, tuned=0, col="macro_f1"):
    out = {}
    for ds in DS:
        x = pp[(pp.setting == ds) & (pp.variant == variant) & (pp.tuned == tuned)]
        x = x.drop_duplicates(["split_seed", "seed"]).set_index(["split_seed", "seed"])[col]
        out[ds] = x.sort_index() if len(x) else None
    return out
for rule, sfx in [("S", "_S"), ("C05", "_C05"), ("C01", "_C01")]:
    P(f"[{rule} macro_f1]")
    row("AURA Stouffer (release p)", pps("V2_stouffer" + sfx), std=True)
    row("AURA Fisher (release p)", pps("V2_conf" + sfx), std=True)
    row("AURA w/o r (Fisher)", pps("V2_wo_r" + sfx))
    row("AURA best single", pps("V2_best_single" + sfx))
    for b in ["LUNAR", "IFOREST", "AE", "ECOD", "DEEPSVDD", "HSTREES", "DAGMM", "DIF"]:
        row(b, pps(f"{b}{sfx}"), std=(b == "LUNAR"))
    for b in ["LUNAR", "IFOREST"]:
        row(b + " tuned", pps(f"{b}{sfx}", tuned=1))
    if rule == "S": row("GBDT", pps("GBDT_S"))
    P(f"[{rule} benign_fpr]")
    row("AURA Stouffer", pps("V2_stouffer" + sfx, col="benign_fpr"))
    row("LUNAR", pps("LUNAR" + sfx, col="benign_fpr"))
P("variants available: " + ", ".join(sorted(pp.variant.unique())))
comp("partitions: AURA Stouffer S vs LUNAR S (runs as units)", pps("V2_stouffer_S"), pps("LUNAR_S"))
comp("partitions: AURA Stouffer C05 vs LUNAR C05", pps("V2_stouffer_C05"), pps("LUNAR_C05"))
comp("partitions: AURA Stouffer C05 vs LUNAR tuned C05", pps("V2_stouffer_C05"), pps("LUNAR_C05", tuned=1))
comp("partitions: AURA Stouffer C05 vs AURA Fisher C05 (two-sided)", pps("V2_stouffer_C05"), pps("V2_conf_C05"), alt="two-sided")
comp("partitions: AURA Stouffer S vs AURA Stouffer C05 (cost)", pps("V2_stouffer_S"), pps("V2_stouffer_C05"))
P("partition-level means (mean over 2 seeds), AURA Stouffer C05 minus LUNAR C05, wins over 5 partitions:")
for rule in ["S", "C05"]:
    a = pps("V2_stouffer_" + rule); l = pps("LUNAR_" + rule)
    for ds in DS:
        d = (a[ds] - l[ds]).groupby(level=0).mean()
        P(f"   {rule} {ds:11s} " + " ".join(f"{v:+.3f}" for v in d.values) + f"  wins {(d > 0).sum()}/5")
P("AURA Stouffer C05 FPR per partition range:")
for ds in DS:
    x = pps("V2_stouffer_C05", col="benign_fpr")[ds]; P(f"   {ds:11s} min {x.min():.3f} max {x.max():.3f}")
P("LUNAR tuned hparam choices: " + str(pp[(pp.tuned == 1) & (pp.method == "LUNAR") & (pp.rule == "S")].groupby("setting").hparam.value_counts().to_dict()))

# ---------------------------------------------------------------- 6. temporal
P("=" * 100); P("6. Day-ordered CICIDS2017 (5 seeds)")
tv = pd.read_csv(f"{ROOT}/temporal_variants_per_seed.csv")
tb = pd.read_csv(f"{ROOT}/temporal_baselines_per_seed.csv")
for day in ["thursday", "friday"]:
    P(f"[{day}] macro_f1 / recall / roc_auc / benign_fpr / oracle")
    for v in ["V3_smooth_stouffer_S", "V3_smooth_stouffer_C05", "V3_recal_stouffer_C05", "V3_mondrian_stouffer_C05",
              "V3_aci_phi01_stouffer_C05", "V3_aci_phi05_stouffer_C05", "REL_V2_conf_S", "REL_V2_conf_C05", "REL_V2_conf_C05_recal_unlabelled"]:
        x = tv[(tv.test == day) & (tv.variant == v)]
        if len(x) == 0: continue
        extra = ""
        if "aci" in v: extra = f" n_audited {x.n_audited.mean():.0f} alpha_end {x.alpha_end.mean():.4f}"
        P(f"   {v:34s} {x.macro_f1.mean():.3f}+-{x.macro_f1.std():.3f} {x.recall.mean():.3f} {x.roc_auc.mean():.3f} {x.benign_fpr.mean():.3f} {x.oracle_macro_f1.mean():.3f} n={len(x)}{extra}")
    for v in sorted(tb.variant.unique()):
        x = tb[(tb.test == day) & (tb.variant == v)]
        if len(x) == 0: continue
        P(f"   {v:34s} {x.macro_f1.mean():.3f}+-{x.macro_f1.std():.3f} {x.recall.mean():.3f} {x.roc_auc.mean():.3f} {x.benign_fpr.mean():.3f} {x.oracle_macro_f1.mean():.3f} n={len(x)}")
x = tv[(tv.test == "friday") & (tv.variant == "V3_mondrian_stouffer_C05")]
P(f"Mondrian Friday: n_categories {x.n_categories.mean():.1f}, cat_fpr_maxdev {x.cat_fpr_maxdev.mean():.3f}; pooled maxdev "
  f"{tv[(tv.test=='friday')&(tv.variant=='V3_smooth_stouffer_C05')].cat_fpr_maxdev.mean():.3f}")
x = tv[(tv.variant == "V3_aci_phi01_stouffer_C05")]
P("ACI phi .01 per day n_audited: " + str(x.groupby("test").n_audited.mean().to_dict()) + " n_feedback " + str(x.groupby("test").n_feedback.mean().to_dict()))
P("ACI phi .01 per-seed FPR: " + str(x.groupby("test").benign_fpr.agg(["min", "max"]).round(3).to_dict()))
P("default per-seed Friday FPR: " + str(tv[(tv.test=="friday")&(tv.variant=="V3_smooth_stouffer_C05")].benign_fpr.round(3).tolist()))

# ---------------------------------------------------------------- 7. sensitivity
P("=" * 100); P("7. Sensitivity (release Fisher model, train-only, split 42, 3 seeds)")
sv = pd.concat([pd.read_csv(f"{ROOT}/sensitivity_v5_per_seed.csv"), pd.read_csv(f"{ROOT}/sensitivity_v5_per_seed_cicids.csv")], ignore_index=True)
for var in ["V2_conf_S", "V2_conf_C05"]:
    x = sv[sv.variant == var].groupby(["factor", "value", "setting"]).macro_f1.mean().unstack("setting")[DS]
    P(f"[{var}]"); P(x.round(3).to_string())
    dflt = x.loc[("default", "default")]
    P("max |delta| from default: " + str((x - dflt).abs().max().round(3).to_dict()))
x = sv[sv.variant == "V2_conf_C05"].groupby(["factor", "value", "setting"]).n_ref_B.mean().unstack("setting")
P("[|B| by setting]"); P(x.round(0).to_string())

# ---------------------------------------------------------------- 8. holdout
P("=" * 100); P("8. DDoS+DoS hold-out (CICIoT2023)")
ho = pd.read_csv(f"{ROOT}/holdout_dos_per_seed.csv")
P(ho.groupby(["variant", "test"])[["recall", "macro_f1", "benign_fpr"]].agg(["mean", "std"]).round(4).to_string())
P("n_heldout " + str(ho.n_heldout.unique()) + " seeds " + str(ho.seed.nunique()) + " n_val_dos_like " + str(ho.n_val_dos_like.unique()))

# ---------------------------------------------------------------- 9. reference-size spread, ranks, selections
P("=" * 100); P("9. Conditional spread for |B| = 93 at alpha 0.05, and binomial test-sampling sd for 372 benign flows")
from scipy.stats import beta
m, a = 93, 0.05
k = int(np.floor(a * (m + 1)))
P(f"   conservative rule: Beta({k},{m+1-k}) mean {k/(m+1):.3f} q95 {beta.ppf(.95,k,m+1-k):.3f} q99 {beta.ppf(.99,k,m+1-k):.3f} q999 {beta.ppf(.999,k,m+1-k):.3f}")
P(f"   smoothed rule (approx. Beta(a(m+1),(1-a)(m+1))): q05 {beta.ppf(.05,a*(m+1),(1-a)*(m+1)):.3f} q95 {beta.ppf(.95,a*(m+1),(1-a)*(m+1)):.3f} q99 {beta.ppf(.99,a*(m+1),(1-a)*(m+1)):.3f}; sd {np.sqrt(a*(1-a)/(m+2)):.3f}")
P(f"   binomial sd of a rate of 0.05 over 372 flows: {np.sqrt(.05*.95/372):.3f}")
P("Average ranks (Macro-F1, S rule table): baselines = release values printed in the manuscript (Table main); AURA rows = v6 default")
tab = {"AURA-S": [0.965, 1.000, 0.897, 0.855], "AURA-C": [0.741, 0.984, 0.891, 0.839],
       "LUNAR": [0.958, 1.000, 0.899, 0.840], "AE": [0.711, 1.000, 0.874, 0.827], "DAGMM": [0.733, 1.000, 0.750, 0.751],
       "DeepSVDD": [0.673, 0.963, 0.772, 0.795], "IForest": [0.766, 0.750, 0.835, 0.750], "HS-Trees": [0.619, 0.864, 0.829, 0.741],
       "ECOD": [0.660, 0.575, 0.836, 0.695], "DIF": [0.709, 0.716, 0.494, 0.768]}
# check AURA rounded values against the computed means
for nm, v in [("AURA-S", DEF_S), ("AURA-C", DEF_C05)]:
    got = [round(mvs(v)[ds].mean(), 3) for ds in DS]
    assert got == tab[nm], (nm, got)
df = pd.DataFrame(tab, index=DS).T
rk = df.rank(axis=0, ascending=False, method="average")
P((pd.concat([df.mean(axis=1).round(3).rename("mean"), df.min(axis=1).rename("worst"), rk.mean(axis=1).rename("avg_rank")], axis=1)).sort_values("avg_rank").to_string())
P("Selections of the default model (K mode):")
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == DEF_C05)]
    P(f"   {ds:11s} K range {x.k_clusters.min()}-{x.k_clusters.max()} mode {x.k_clusters.mode().iloc[0]}")

# ---------------------------------------------------------------- 10. exp13 Mondrian confirmation (part 5)
P("=" * 100); P("10. exp13 Mondrian confirmation: train-only preprocessing, smoothed p-values; held-out = split seeds 101-404")
R5 = ROOT
m5 = pd.concat([pd.read_csv(f"{R5}/mondrian_confirm_per_run.csv"), pd.read_csv(f"{R5}/mondrian_confirm_per_run_cicids.csv")], ignore_index=True)
P("fit_scope counts: " + str(m5.groupby(["setting", "fit_scope"]).apply(lambda x: x[["split_seed", "seed"]].drop_duplicates().shape[0]).to_dict()))
m5 = m5[m5.fit_scope == "train"]
def g5(method, rule, ref, alpha=0.05, col="macro_f1", held=True):
    out = {}
    for ds in DS:
        x = m5[(m5.setting == ds) & (m5.method == method) & (m5.rule == rule) & (m5.ref == ref)]
        x = x[x.alpha.isna()] if rule == "S" else x[np.isclose(x.alpha, alpha)]
        if held: x = x[x.split_seed != 42]
        x = x.drop_duplicates(["split_seed", "seed"]).set_index(["split_seed", "seed"])[col]
        out[ds] = x.sort_index() if len(x) else None
    return out
for held, lab in [(True, "HELD-OUT 101-404"), (False, "ALL 5 partitions")]:
    P(f"#### {lab}")
    for alpha in [0.05, 0.01]:
        P(f"[macro_f1 alpha {alpha}] / [benign_fpr]")
        for meth, refs in [("AURA-Fisher", ["B"]), ("AURA-Stouffer", ["B"]), ("LUNAR", ["B", "AB"]), ("KNN", ["B", "AB"]), ("AE", ["B", "AB"])]:
            for ref in refs:
                for rule in ["C_pooled", "C_mondrian_auraK", "C_mondrian_ownK"]:
                    row(f"{meth} {rule} {ref}", g5(meth, rule, ref, alpha, held=held))
                    row(f"   fpr", g5(meth, rule, ref, alpha, col="benign_fpr", held=held))
    P("[S rule macro_f1]")
    for meth in ["AURA-Fisher", "AURA-Stouffer", "LUNAR", "KNN", "AE"]:
        row(f"{meth} S", g5(meth, "S", "val", held=held))
    F = g5("AURA-Fisher", "C_pooled", "B", held=held)
    comp(f"{lab}: AURA-Fisher C pooled B vs LUNAR C pooled AB", F, g5("LUNAR", "C_pooled", "AB", held=held))
    comp(f"{lab}: AURA-Fisher C pooled B vs LUNAR C pooled B", F, g5("LUNAR", "C_pooled", "B", held=held))
    comp(f"{lab}: AURA-Fisher C pooled B vs KNN C pooled AB", F, g5("KNN", "C_pooled", "AB", held=held))
    comp(f"{lab}: AURA-Fisher C pooled B vs AE C pooled AB", F, g5("AE", "C_pooled", "AB", held=held))
    comp(f"{lab}: AURA-Fisher S vs LUNAR S", g5("AURA-Fisher", "S", "val", held=held), g5("LUNAR", "S", "val", held=held))
    comp(f"{lab}: AURA-Fisher S vs LUNAR S (two-sided)", g5("AURA-Fisher", "S", "val", held=held), g5("LUNAR", "S", "val", held=held), alt="two-sided")
    comp(f"{lab}: Stouffer vs Fisher C pooled (two-sided)", g5("AURA-Stouffer", "C_pooled", "B", held=held), F, alt="two-sided")
    comp(f"{lab}: Stouffer vs Fisher C pooled (one-sided)", g5("AURA-Stouffer", "C_pooled", "B", held=held), F)
    comp(f"{lab}: AURA-Fisher Mondrian ownK B vs LUNAR Mondrian ownK AB (two-sided)", g5("AURA-Fisher", "C_mondrian_ownK", "B", held=held), g5("LUNAR", "C_mondrian_ownK", "AB", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Stouffer Mondrian ownK B vs LUNAR Mondrian ownK AB (two-sided)", g5("AURA-Stouffer", "C_mondrian_ownK", "B", held=held), g5("LUNAR", "C_mondrian_ownK", "AB", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Fisher Mondrian auraK B vs LUNAR Mondrian auraK AB (two-sided)", g5("AURA-Fisher", "C_mondrian_auraK", "B", held=held), g5("LUNAR", "C_mondrian_auraK", "AB", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Fisher Mondrian ownK B vs LUNAR Mondrian ownK B (two-sided)", g5("AURA-Fisher", "C_mondrian_ownK", "B", held=held), g5("LUNAR", "C_mondrian_ownK", "B", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Fisher Mondrian auraK B vs LUNAR Mondrian auraK B (two-sided)", g5("AURA-Fisher", "C_mondrian_auraK", "B", held=held), g5("LUNAR", "C_mondrian_auraK", "B", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Stouffer Mondrian auraK B vs LUNAR Mondrian auraK AB (two-sided)", g5("AURA-Stouffer", "C_mondrian_auraK", "B", held=held), g5("LUNAR", "C_mondrian_auraK", "AB", held=held), alt="two-sided")
    comp(f"{lab}: AURA-Fisher Mondrian auraK vs pooled (two-sided)", g5("AURA-Fisher", "C_mondrian_auraK", "B", held=held), F, alt="two-sided")
    comp(f"{lab}: LUNAR Mondrian ownK AB vs pooled AB (two-sided)", g5("LUNAR", "C_mondrian_ownK", "AB", held=held), g5("LUNAR", "C_pooled", "AB", held=held), alt="two-sided")
    P("partition-level wins AURA-Fisher C pooled B - LUNAR C pooled AB:")
    L = g5("LUNAR", "C_pooled", "AB", held=held)
    for ds in DS:
        d = (F[ds] - L[ds]).groupby(level=0).mean(); P(f"   {ds:11s} " + " ".join(f"{v:+.3f}" for v in d.values) + f" wins {(d>0).sum()}/{len(d)}")
x = m5[(m5.method=="AURA-Fisher")&(m5.rule=="C_mondrian_auraK")&np.isclose(m5.alpha.fillna(-1),0.05)]
P("AURA K-means categories per dataset (mean n_cat_auraK, n_cat_ownK): " + str(x.groupby("setting")[["n_cat_auraK","n_cat_ownK"]].mean().round(1).to_dict()))

# ---------------------------------------------------------------- 11. FISHER default (smoothed) on the fixed partition
P("=" * 100); P("11. Default = learned Fisher with smoothed p-values (V3_smooth), fixed partition split 42, 10 seeds")
FD_S, FD_C05, FD_C01, FD_C10 = "V3_smooth_S", "V3_smooth_C05", "V3_smooth_C01", "V3_smooth_C10"
FA = mvs(FD_C05)
for col in ["macro_f1", "roc_auc", "pr_auc", "recall", "benign_fpr", "oracle_macro_f1"]:
    row(f"S {col}", mvs(FD_S, col), std=(col == "macro_f1"))
for v in [FD_C10, FD_C05, FD_C01]:
    for col in ["macro_f1", "recall", "benign_fpr"]:
        row(f"{v} {col}", mvs(v, col), std=(col == "macro_f1" and v == FD_C05))
P("per-seed FPR range at 0.05 (Fisher default):")
for ds in DS:
    x = mvs(FD_C05, "benign_fpr")[ds]; P(f"   {ds:11s} {x.min():.3f}-{x.max():.3f}")
P("per-seed FPR range at 0.10 / 0.01 CICIoT2023: " + f"{mvs(FD_C10,'benign_fpr')['CICIoT2023'].mean():.3f} / {mvs(FD_C01,'benign_fpr')['CICIoT2023'].mean():.3f}")
for b in ["LUNAR", "KNN", "AE", "IFOREST", "ECOD_JOINT"]:
    for ref in ["B", "AB"]:
        comp(f"FISHER AURA-C vs {b} ref {ref}", FA, cbs(f"{b}_C05_{ref}"))
comp("LUNAR ref AB better than FISHER AURA-C", cbs("LUNAR_C05_AB"), FA)
comp("FISHER AURA-S vs LUNAR S", mvs(FD_S), cbs("LUNAR_S"))
comp("FISHER AURA-S vs LUNAR S (two-sided)", mvs(FD_S), cbs("LUNAR_S"), alt="two-sided")
comp("FISHER AURA-S vs LUNAR S roc", mvs(FD_S, "roc_auc"), cbs("LUNAR_S", "roc_auc"))
comp("FISHER AURA-S vs LUNAR S pr", mvs(FD_S, "pr_auc"), cbs("LUNAR_S", "pr_auc"), alt="two-sided")
comp("FISHER S vs C05 (cost)", mvs(FD_S), FA)
comp("FISHER Mondrian latent vs pooled (two-sided)", mvs("V3_mondrian_C05"), FA, alt="two-sided")
P("fusion rules vs FISHER default (one-sided default better):")
RULES2 = [("V3_smooth_stouffer_C05", "learned Stouffer"), ("V3_det_clipped_C05", "learned Fisher previous"),
          ("V3_fuse_cauchy_learned_C05", "learned Cauchy"), ("V3_fuse_minp_learned_C05", "weighted min"),
          ("V3_fuse_minp_C05", "min four"), ("V3_fuse_minp_dx_C05", "min dx"), ("V3_fuse_stouffer_C05", "equal Stouffer"),
          ("V3_fuse_fisher_eq_C05", "equal Fisher"), ("V3_fuse_cauchy_C05", "equal Cauchy"), ("V3_wo_r_C05", "w/o r (Fisher)"),
          ("V3_best_single_C05", "best single")]
P("[C05]"); row("default Fisher", FA)
for v, n in RULES2: row(n, mvs(v))
P("[S]"); row("default Fisher", mvs(FD_S))
for v, n in RULES2: row(n, mvs(v.replace("_C05", "_S")))
for v, n in RULES2:
    comp(f"Fisher default vs {n}", FA, mvs(v))
    comp(f"{n} vs Fisher default (two-sided)", mvs(v), FA, alt="two-sided")
P("weights / selections of Fisher default:")
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == FD_C05)]
    P(f"   {ds:11s} {x.w_r.mean():.2f}/{x.w_c.mean():.2f}/{x.w_d.mean():.2f}/{x.w_x.mean():.2f}  w_r==0 {(x.w_r == 0).sum()}/10 latent {x.discovery.value_counts().to_dict()} raw {x.raw_discovery.value_counts().to_dict()} K {x.k_clusters.min()}-{x.k_clusters.max()} mode {x.k_clusters.mode().iloc[0]}")
P("AURA-U Fisher:")
row("U S", mvs("V3_U_S")); row("U C05", mvs("V3_U_C05")); row("U C05 fpr", mvs("V3_U_C05", "benign_fpr"))
comp("Fisher vs U Fisher C05 (two-sided)", FA, mvs("V3_U_C05"), alt="two-sided")
comp("Fisher vs U Fisher S (two-sided)", mvs(FD_S), mvs("V3_U_S"), alt="two-sided")
comp("U Fisher C05 vs LUNAR AB", mvs("V3_U_C05"), cbs("LUNAR_C05_AB"))
for ds in DS:
    x = mv[(mv.setting == ds) & (mv.variant == "V3_U_C05")]
    P(f"   {ds:11s} same_selection {x.same_selection_as_labelled.sum()}/10")
P("CICIoT2023 zero-alarm / unique pT for Fisher default C01: " + str(mv[(mv.setting=='CICIoT2023')&(mv.variant==FD_C01)].alarm_rate.eq(0).sum()))
P("Temporal, Fisher versions:")
for day in ["thursday", "friday"]:
    for v in ["V3_smooth_S", "V3_smooth_C05", "V3_recal_C05", "V3_mondrian_C05", "V3_aci_phi01_C05", "V3_aci_phi05_C05"]:
        x = tv[(tv.test == day) & (tv.variant == v)]
        if len(x) == 0: continue
        ex = f" n_aud {x.n_audited.mean():.0f} fb {x.n_feedback.mean():.0f}" if "aci" in v else ""
        ex += f" maxdev {x.cat_fpr_maxdev.mean():.3f}" if "mondrian" in v or v=="V3_smooth_C05" else ""
        P(f"   {day:8s} {v:22s} F1 {x.macro_f1.mean():.3f} rec {x.recall.mean():.3f} roc {x.roc_auc.mean():.3f} fpr {x.benign_fpr.mean():.3f} orc {x.oracle_macro_f1.mean():.3f}{ex}")
P("Average ranks with Fisher default rows (baselines = release values in Table main):")
tab2 = dict(tab); tab2["AURA-S"] = [round(mvs(FD_S)[ds].mean(), 3) for ds in DS]; tab2["AURA-C"] = [round(FA[ds].mean(), 3) for ds in DS]
df2 = pd.DataFrame(tab2, index=DS).T; rk2 = df2.rank(axis=0, ascending=False, method="average")
P(pd.concat([df2, df2.mean(axis=1).round(3).rename("mean"), df2.min(axis=1).rename("worst"), rk2.mean(axis=1).rename("avg_rank")], axis=1).sort_values("avg_rank").to_string())

open(OUT, "w").write(buf.getvalue())
print(buf.getvalue())
