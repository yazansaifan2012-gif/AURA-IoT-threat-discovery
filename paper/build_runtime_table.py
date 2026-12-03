"""Build tab_runtime.tex from results/runtime_v5/runtime_v5.csv (deployed four-evidence model, seed 0)
plus the baseline measurements of the earlier runtime session (same workstation).
usage: python3 build_runtime_table.py <runtime_v5.csv> <out tab_runtime.tex>   (prints a JSON summary)"""
import sys, json, pandas as pd

BASE = {  # dataset -> method -> (train_s, ms_per_row, rows_per_s, mem_mb = RSS increment + GPU peak)
 "TON-IoT":    {"ECOD": (1, 0.016, 63411, 112),  "DIF": (80, 2.218, 451, 390),    "DAGMM": (130, 0.001, 968270, 48)},
 "Edge-IIoT":  {"ECOD": (0, 0.013, 74421, 90),   "DIF": (50, 3.111, 321, 422),    "DAGMM": (62, 0.000, 2668561, 44)},
 "CICIoT2023": {"ECOD": (1, 0.009, 105583, 46),  "DIF": (5, 3.101, 322, 252),     "DAGMM": (9, 0.001, 1699606, 33)},
 "CICIDS2017": {"ECOD": (23, 0.065, 15308, 3011), "DIF": (3766, 2.582, 387, 4760), "DAGMM": (5424, 0.000, 5419289, 628)},
}
ORDER = ["TON-IoT", "Edge-IIoT", "CICIoT2023", "CICIDS2017"]
STAGES = ["encoder_latent_s", "reconstruction_s", "cluster_distance_s", "two_detectors_s", "conformal_fusion_s"]
DAG, DDAG, BS = "$^{\\dagger}$", "$^{\\ddagger}$", "\\\\"

def fi(x): return f"{int(round(x)):,}"

def main(csv, out):
    df = pd.read_csv(csv)
    df = df[df.seed == 0].drop_duplicates("dataset", keep="last").set_index("dataset")
    rows, summary = [], {}
    for d in ORDER:
        if d in df.index:
            r = df.loc[d]
            rows.append(f"{d} & AURA & {fi(r.fit_time_s)} & {r.score_ms_per_row:.3f} & {fi(r.rows_per_s)} & "
                        f"{fi(r.score_rss_mb)}{DAG} / {fi(r.fit_gpu_peak_mb)}{BS}")
            st = {k: float(r[k]) for k in STAGES if k in r}
            summary[d] = dict(fit_s=float(r.fit_time_s), ms=float(r.score_ms_per_row), rows_s=float(r.rows_per_s),
                              rss=float(r.score_rss_mb), gpu_fit=float(r.fit_gpu_peak_mb), disc=str(r.discovery),
                              raw=str(r.raw_discovery), stages=st,
                              detector_share=round(st["two_detectors_s"] / sum(st.values()), 3) if st else None)
        else:
            rows.append(f"{d} & AURA & -- & -- & -- & --{BS}")
        for m, (t, ms, rps, mem) in BASE[d].items():
            rows.append(f" & {m} & {fi(t)} & {ms:.3f} & {fi(rps)} & {fi(mem)}{DDAG}{BS}")
        rows.append("\\addlinespace")
    rows.pop()
    cap = ("Training time, per-flow scoring latency, throughput and memory of the deployed four-evidence AURA model and of the three "
           "baselines with the most different cost profiles (RTX A5500 workstation; the autoencoder and DAGMM train on the GPU, every "
           "other stage runs on the CPU). The AURA row is the frozen model of seed 0 of the main runs: its training time covers the "
           "autoencoder, the clustering, all nine candidate detectors, both selections, the weight search and the conformal references; "
           "its scoring time covers the encoder, the reconstruction error, the cluster distance, the two selected detectors, the four "
           "conformal rank lookups and the fused $p$-value. " + DAG + "peak resident memory of the whole process during scoring, which "
           "includes the PyTorch and CUDA runtime (about 1.2~GB before any data is loaded), followed by the GPU peak during training; "
           + DDAG + "increment over the process baseline plus GPU peak, from the earlier baseline session on the same machine, so the "
           "two memory figures are not on one scale.")
    tex = ("\\begin{table}[!t]\n\\centering\\footnotesize\n\\caption{" + cap + "}\n\\label{tab:runtime}\n"
           "\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{llrrrr}\n\\toprule\n"
           "Dataset & Method & Train (s) & Score (ms/row) & Rows/s & Memory (MB)" + BS + "\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(out, "w").write(tex)
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
