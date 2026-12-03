r"""
runtime_v5.py -- wall-clock and memory of the FULL four-evidence AURA v5 model.

Times (a) the whole fit: autoencoder, clustering, nine candidate detectors, selection on
V_sel, composite weight search and conformal references; and (b) one scoring pass over the
test split with the frozen model: encoder, cluster distance, the two selected detectors,
four conformal rank lookups, the weighted sum and p_T. Memory = process RSS (psutil) and
CUDA peak during the block. One seed per dataset (seed 0, the same seed as the main runs).

Run from the project root, after exp7_aura_v5.py / aura_v5_core.py are in place:
    py runtime_v5.py --data_path data\TON-IoT    --dataset_name TON-IoT    --results_dir results_v2\runtime_v5
    py runtime_v5.py --data_path data\Edge-IIoT  --dataset_name Edge-IIoT  --results_dir results_v2\runtime_v5
    py runtime_v5.py --data_path data\CICIOT2023 --dataset_name CICIoT2023 --results_dir results_v2\runtime_v5
    py runtime_v5.py --data_path data\CICI20     --dataset_name CICIDS2017 --results_dir results_v2\runtime_v5
"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import psutil, torch
from src.data_preprocessing import run_preprocessing
import aura_v5_core as core
import exp7_aura_v5 as E


def timed(fn):
    proc = psutil.Process(os.getpid())
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    out = fn()
    if cuda:
        torch.cuda.synchronize()
    el = time.perf_counter() - t0
    rss1 = proc.memory_info().rss
    gpu = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
    return out, el, max(rss0, rss1) / 2**20, gpu


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True); p.add_argument("--dataset_name", required=True)
    p.add_argument("--results_dir", default="results_v2/runtime_v5"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--latent_dim", type=int, default=16); p.add_argument("--k_clusters", type=int, default=None)
    p.add_argument("--discovery_components", type=int, default=None); p.add_argument("--discovery_reg_covar", type=float, default=1e-3)
    p.add_argument("--ae_contamination", type=float, default=0.0)
    a = p.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    mdir = os.path.join("models_v2", "runtime_v5", a.dataset_name)
    splits, _ = run_preprocessing(data_path=a.data_path, artifacts_dir=mdir, results_dir=a.results_dir,
                                  ae_contamination=a.ae_contamination)
    X_ae, X_val, y_val, X_te, y_te = splits["X_ae_train"], splits["X_val"], np.asarray(splits["y_val"]), splits["X_test"], splits["y_test"]
    seed = a.seed

    # ---------------- fit (everything up to a frozen model)
    def fit():
        sel_idx, cal_idx = core.sel_cal_split(y_val, seed)
        model, device, km, disc = E.fit_representation(X_ae, X_val[sel_idx], y_val[sel_idx], a, seed, mdir)
        raw_val = core.raw_signals(model, device, km, disc, X_val)
        raw_sel = {k: raw_val[k][sel_idx] for k in core.COMPONENTS}
        inv = core.orientation_from_val(raw_sel, y_val[sel_idx])
        rng = np.random.default_rng(10_000 + seed)
        perm = rng.permutation(cal_idx); h = len(perm) // 2
        ia, ib = np.sort(perm[:h]), np.sort(perm[h:])
        cs = core.ConformalSpace(raw_val, inv, ia, ib)
        ev = cs.evidence(raw_sel)
        w, _ = core.search_weights(ev, y_val[sel_idx], active=core.COMPONENTS, objective="composite", seed=seed)
        cs.fit_T(w)
        return model, device, km, disc, cs, w
    (model, device, km, disc, cs, w), t_fit, rss_fit, gpu_fit = timed(fit)

    # ---------------- score the test split with the frozen model (one warm pass on 1k rows first)
    def score(X):
        raw = core.raw_signals(model, device, km, disc, X)
        T = core.fuse(cs.evidence(raw), w)
        return T, cs.p_T(T)
    score(X_te[:1000])
    (T, pT), t_sc, rss_sc, gpu_sc = timed(lambda: score(X_te))
    n = len(X_te)
    row = dict(dataset=a.dataset_name, seed=seed, n_test=n, discovery=disc["method"], raw_discovery=disc["raw_method"],
               k_clusters=int(km.n_clusters), w=json.dumps(w), fit_time_s=round(t_fit, 2), fit_rss_mb=round(rss_fit, 1),
               fit_gpu_peak_mb=round(gpu_fit, 1), score_time_s=round(t_sc, 3), score_ms_per_row=round(1000 * t_sc / n, 4),
               rows_per_s=round(n / t_sc, 1), score_rss_mb=round(rss_sc, 1), score_gpu_peak_mb=round(gpu_sc, 1),
               device=str(device), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    # per-stage scoring breakdown
    from src.latent_extraction import extract_latent
    from src.reconstruction_error import compute_reconstruction_error
    from src.cluster_distance import compute_cluster_distance
    from src.threat_discovery import compute_threat_discovery
    stages = {}
    _, stages["encoder_latent_s"], _, _ = timed(lambda: extract_latent(model, X_te, device))
    Z = extract_latent(model, X_te, device)
    _, stages["reconstruction_s"], _, _ = timed(lambda: compute_reconstruction_error(model, X_te, device))
    _, stages["cluster_distance_s"], _, _ = timed(lambda: compute_cluster_distance(km, Z))
    _, stages["two_detectors_s"], _, _ = timed(lambda: compute_threat_discovery(Z, disc, X=X_te))
    raw = core.raw_signals(model, device, km, disc, X_te)
    _, stages["conformal_fusion_s"], _, _ = timed(lambda: cs.p_T(core.fuse(cs.evidence(raw), w)))
    row.update({k: round(v, 3) for k, v in stages.items()})
    out = os.path.join(a.results_dir, "runtime_v5.csv")
    df = pd.concat([pd.read_csv(out), pd.DataFrame([row])]) if os.path.exists(out) else pd.DataFrame([row])
    df.to_csv(out, index=False)
    print(json.dumps(row, indent=1))
    print(f"[runtime_v5] written {out}")


if __name__ == "__main__":
    main()
