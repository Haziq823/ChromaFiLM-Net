"""
ChromaFiLM-Net: 5-Fold IHC4BC Training, External AIDPATH WSI Evaluation,
Stratified Few-Shot Anchoring, and Uncertainty-Guided Selective Triage.

Usage:
  python train_eval.py --biomarker ER --backbone efficientnet_b1 \
      --ihc_manifest manifests/manifest_ihc4bc_ER.csv \
      --aid_manifest aidpath_tiles/aidpath_tiles_ER_index.csv \
      --out_dir results/
"""

import os
import gc
import argparse
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    f1_score,
    accuracy_score,
    roc_curve,
)

from chromafilm_net import ChromaFiLMNet, chromafilm_loss


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lin_ccc(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mt, mp = yt.mean(), yp.mean()
    vt, vp = yt.var(), yp.var()
    cov = np.mean((yt - mt) * (yp - mp))
    return float((2.0 * cov) / (vt + vp + (mt - mp) ** 2 + 1e-8))


class PatchDataset(Dataset):
    def __init__(self, paths, labels=None, train: bool = False):
        self.paths = list(paths)
        self.labels = labels
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = Image.open(self.paths[idx]).convert("RGB").resize((256, 256), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if self.train:
            if random.random() < 0.5:
                arr = arr[:, ::-1, :]
            if random.random() < 0.5:
                arr = arr[::-1, :, :]
            k = random.randint(0, 3)
            if k:
                arr = np.rot90(arr, k)
            if random.random() < 0.5:
                arr = np.clip(arr * random.uniform(0.92, 1.08), 0.0, 1.0)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        if self.labels is None:
            return x
        return x, torch.tensor(self.labels[idx] / 100.0, dtype=torch.float32)


def set_trainable_stage(model: ChromaFiLMNet, stage: int = 1):
    if stage == 1:
        for p in model.morph_enc.parameters():
            p.requires_grad = False
        modules = [
            model.stem, model.c_s1, model.c_s2, model.c_s3, model.c_s4,
            model.c_s5, model.fuse_proj, model.pool, model.head, model.mu_head,
        ]
        for m in modules:
            for p in m.parameters():
                p.requires_grad = True
        if model.use_film:
            for p in model.film_16.parameters():
                p.requires_grad = True
            for p in model.film_32.parameters():
                p.requires_grad = True
        if model.logvar_head is not None:
            for p in model.logvar_head.parameters():
                p.requires_grad = True
    else:
        params = list(model.morph_enc.parameters())
        cut = int(len(params) * 0.50)
        for i, p in enumerate(params):
            p.requires_grad = (i >= cut)


def balance_ihc4bc_manifest(df: pd.DataFrame, max_per_patient: int = 110, seed: int = 42) -> pd.DataFrame:
    parts = []
    for _, grp in df.groupby("patient_id", sort=True):
        if len(grp) > max_per_patient:
            grp = grp.sample(n=max_per_patient, random_state=seed)
        parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def run_anchoring_sweep(df_wsi: pd.DataFrame, bm: str, ks=(0, 4, 6, 10, 20), n_trials: int = 50, seed: int = 42):
    yt = df_wsi["yt"].values
    yp = df_wsi["yp"].values
    neg_idx = np.where(yt < 1.0)[0]
    pos_idx = np.where(yt >= 1.0)[0]
    rows = []
    rng = np.random.default_rng(seed)

    for k in ks:
        if k == 0:
            rows.append({
                "Biomarker": bm, "k": 0, "Test_N": len(yt),
                "MAE": f"{mean_absolute_error(yt, yp):.2f}±0.00",
                "R2": r2_score(yt, yp), "CCC": lin_ccc(yt, yp),
                "AUC1": roc_auc_score((yt >= 1.0).astype(int), yp),
                "AUC10": roc_auc_score((yt >= 10.0).astype(int), yp),
            })
            continue

        maes, r2s, cccs, accs, f1s, a1s, a10s = [], [], [], [], [], [], []
        n_neg_cal = min(max(1, k // 4), len(neg_idx) // 2)
        n_pos_cal = k - n_neg_cal
        for _ in range(n_trials):
            cal = np.concatenate([
                rng.choice(neg_idx, size=n_neg_cal, replace=False),
                rng.choice(pos_idx, size=n_pos_cal, replace=False),
            ])
            tst = np.setdiff1d(np.arange(len(yt)), cal)
            A = np.vstack([yp[cal], np.ones(len(cal))]).T
            slope, intercept = np.linalg.lstsq(A, yt[cal], rcond=None)[0]
            slope = max(0.05, slope)
            yp_cal = np.clip(slope * yp[tst] + intercept, 0.0, 100.0)

            fpr, tpr, ths = roc_curve((yt[cal] >= 1.0).astype(int), np.clip(slope * yp[cal] + intercept, 0, 100))
            best_th = ths[np.argmax(tpr - fpr)]
            bt = (yt[tst] >= 1.0).astype(int)
            bp = (yp_cal >= best_th).astype(int)

            maes.append(mean_absolute_error(yt[tst], yp_cal))
            r2s.append(r2_score(yt[tst], yp_cal))
            cccs.append(lin_ccc(yt[tst], yp_cal))
            accs.append(accuracy_score(bt, bp) * 100.0)
            f1s.append(f1_score(bt, bp, zero_division=0))
            a1s.append(roc_auc_score(bt, yp_cal))
            a10s.append(roc_auc_score((yt[tst] >= 10.0).astype(int), yp_cal))

        rows.append({
            "Biomarker": bm, "k": k, "Test_N": len(yt) - k,
            "MAE": f"{np.mean(maes):.2f}±{np.std(maes):.2f}",
            "R2": np.mean(r2s), "CCC": np.mean(cccs),
            "Acc1": np.mean(accs), "F1_1": np.mean(f1s),
            "AUC1": np.mean(a1s), "AUC10": np.mean(a10s),
        })
    return pd.DataFrame(rows)


def uncertainty_audit(df_ihc: pd.DataFrame, bm: str):
    err = np.abs(df_ihc["score_pct_006"].values - df_ihc["pred_mu"].values)
    unc = df_ihc["pred_std"].values
    corr = np.corrcoef(err, unc)[0, 1]
    print(f"\n=== Uncertainty Selective Triage ({bm}) | Error-Unc r = {corr:.3f} ===")
    for keep in [1.00, 0.90, 0.80, 0.70]:
        m = unc <= np.quantile(unc, keep)
        print(
            f"  Coverage {int(keep*100):3d}% (Flag {int((1-keep)*100):2d}%): "
            f"MAE = {err[m].mean():.2f}% | "
            f"CCC = {lin_ccc(df_ihc['score_pct_006'].values[m], df_ihc['pred_mu'].values[m]):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate ChromaFiLM-Net")
    parser.add_argument("--biomarker", type=str, required=True, choices=["ER", "PR"])
    parser.add_argument("--backbone", type=str, default=None, help="efficientnet_b1 (ER) or efficientnet_b0 (PR)")
    parser.add_argument("--ihc_manifest", type=str, required=True, help="CSV with local_path, patient_id, fold, score_pct_006")
    parser.add_argument("--aid_manifest", type=str, required=True, help="CSV with local_path, slide_id, score_pct")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--s1_epochs", type=int, default=3)
    parser.add_argument("--s2_epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_learnable_unmix", action="store_true")
    parser.add_argument("--no_film", action="store_true")
    parser.add_argument("--no_uncertainty", action="store_true")
    args = parser.parse_args()

    backbone = args.backbone or ("efficientnet_b1" if args.biomarker == "ER" else "efficientnet_b0")
    learnable_unmix = not args.no_learnable_unmix
    use_film = not args.no_film
    use_uncertainty = not args.no_uncertainty

    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    amp_dtype = torch.bfloat16 if major_cc >= 8 else None
    use_amp = amp_dtype is not None
    torch.backends.cudnn.benchmark = False

    df_ihc = balance_ihc4bc_manifest(pd.read_csv(args.ihc_manifest), max_per_patient=110, seed=args.seed)
    df_aid = pd.read_csv(args.aid_manifest)

    oof_mu = np.zeros(len(df_ihc), dtype=np.float32)
    oof_std = np.zeros(len(df_ihc), dtype=np.float32)
    aid_tile_mus = np.zeros((5, len(df_aid)), dtype=np.float32)
    aid_tile_stds = np.zeros((5, len(df_aid)), dtype=np.float32)

    aid_loader = DataLoader(PatchDataset(df_aid["local_path"], train=False), batch_size=128, shuffle=False, num_workers=2)

    fold_maes = []
    for fold in range(5):
        seed_everything(args.seed + fold)
        tr_idx = df_ihc.index[df_ihc["fold"] != fold].to_numpy()
        va_idx = df_ihc.index[df_ihc["fold"] == fold].to_numpy()

        tr_loader = DataLoader(
            PatchDataset(df_ihc.loc[tr_idx, "local_path"], df_ihc.loc[tr_idx, "score_pct_006"].values, train=True),
            batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
        )
        va_loader = DataLoader(
            PatchDataset(df_ihc.loc[va_idx, "local_path"], df_ihc.loc[va_idx, "score_pct_006"].values, train=False),
            batch_size=128, shuffle=False, num_workers=2, pin_memory=True,
        )

        model = ChromaFiLMNet(backbone, learnable_unmix, use_film, use_uncertainty).to(device)

        # Stage 1: Warmup custom modules
        set_trainable_stage(model, stage=1)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=1e-4)
        for _ in range(args.s1_epochs):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, lv = model(x)
                loss = chromafilm_loss(mu, lv, y, model, use_uncertainty)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        # Stage 2: Differential fine-tuning
        set_trainable_stage(model, stage=2)
        bb_params = [p for p in model.morph_enc.parameters() if p.requires_grad]
        bb_ids = {id(p) for p in bb_params}
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": 1.2e-4},
            {"params": other_params, "lr": 6.0e-4},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.s2_epochs, eta_min=1e-5)

        best_mae, best_state = 1e9, None
        for _ in range(args.s2_epochs):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, lv = model(x)
                loss = chromafilm_loss(mu, lv, y, model, use_uncertainty)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            pv, sv, tv = [], [], []
            with torch.no_grad():
                for x, y in va_loader:
                    x = x.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        mu, lv = model(x)
                    pv.append(mu.float().cpu().numpy() * 100.0)
                    sv.append(torch.exp(0.5 * lv.float()).cpu().numpy() * 100.0)
                    tv.append(y.numpy() * 100.0)
            pv, sv, tv = np.concatenate(pv), np.concatenate(sv), np.concatenate(tv)
            mae_v = mean_absolute_error(tv, pv)
            if mae_v < best_mae:
                best_mae, best_pv, best_sv = mae_v, pv, sv
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        oof_mu[va_idx], oof_std[va_idx] = best_pv, best_sv
        fold_maes.append(best_mae)
        print(f"Fold {fold} | Patch MAE: {best_mae:.2f}% | CCC: {lin_ccc(df_ihc.loc[va_idx, 'score_pct_006'], best_pv):.4f}")
        torch.save(best_state, os.path.join(args.out_dir, "checkpoints", f"ChromaFiLM_{args.biomarker}_fold{fold}.pt"))

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        am, asd = [], []
        with torch.no_grad():
            for x in aid_loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, lv = model(x)
                am.append(mu.float().cpu().numpy() * 100.0)
                asd.append(torch.exp(0.5 * lv.float()).cpu().numpy() * 100.0)
        aid_tile_mus[fold], aid_tile_stds[fold] = np.concatenate(am), np.concatenate(asd)

        del model, opt, sched, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_ihc["pred_mu"], df_ihc["pred_std"] = oof_mu, oof_std
    df_pat = df_ihc.groupby("patient_id").agg(yt=("score_pct_006", "mean"), yp=("pred_mu", "mean")).reset_index()

    df_aid["tile_mu"] = aid_tile_mus.mean(axis=0)
    df_aid["tile_unc"] = np.sqrt((aid_tile_stds ** 2).mean(axis=0) + aid_tile_mus.var(axis=0))

    agg_frac = 0.50 if args.biomarker == "ER" else 0.20
    wsi_rows = []
    for sid, g in df_aid.groupby("slide_id", sort=True):
        vals = np.sort(g["tile_mu"].values)[::-1]
        k_top = max(1, int(round(len(vals) * agg_frac)))
        wsi_rows.append({"slide_id": sid, "yt": g["score_pct"].iloc[0], "yp": float(vals[:k_top].mean()), "unc": float(g["tile_unc"].mean())})
    df_wsi = pd.DataFrame(wsi_rows)

    print(f"\n=== {args.biomarker} SUMMARY ===")
    print(f"IHC4BC 5-Fold Patch MAE: {np.mean(fold_maes):.2f} ± {np.std(fold_maes):.2f}% | "
          f"Patient MAE: {mean_absolute_error(df_pat['yt'], df_pat['yp']):.2f}% | Patient CCC: {lin_ccc(df_pat['yt'], df_pat['yp']):.4f}")
    print(f"AIDPATH 0-Shot WSI MAE: {mean_absolute_error(df_wsi['yt'], df_wsi['yp']):.2f}% | "
          f"CCC: {lin_ccc(df_wsi['yt'], df_wsi['yp']):.4f} | "
          f"AUC@1%: {roc_auc_score((df_wsi['yt'] >= 1.0).astype(int), df_wsi['yp']):.4f} | "
          f"AUC@10%: {roc_auc_score((df_wsi['yt'] >= 10.0).astype(int), df_wsi['yp']):.4f}")

    df_anc = run_anchoring_sweep(df_wsi, args.biomarker, seed=args.seed)
    print("\n=== AIDPATH Few-Shot Anchoring ===")
    print(df_anc.to_string(index=False))
    uncertainty_audit(df_ihc, args.biomarker)

    df_ihc.to_csv(os.path.join(args.out_dir, f"oof_{args.biomarker}.csv"), index=False)
    df_wsi.to_csv(os.path.join(args.out_dir, f"aidpath_wsi_{args.biomarker}.csv"), index=False)
    df_anc.to_csv(os.path.join(args.out_dir, f"aidpath_anchoring_{args.biomarker}.csv"), index=False)


if __name__ == "__main__":
    main()
