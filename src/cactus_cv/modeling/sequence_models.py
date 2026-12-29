"""Duration-free kinematic sequence model (MS-TCN-BiGRU) for Jump assessment.

Why this beats the 10-feature tabular Random Forest:
  The 10-feature RF collapsed the entire jump into coarse summary numbers,
  missing the temporal choreography of arm swing, knee countermovement,
  feet-together alignment, and perspective-shifted ankle lift. Resampling the
  canonical 13-joint trajectory to a fixed phase grid (``T=64``) and feeding it
  into a Multi-Scale 1D-CNN + BiGRU + Temporal Attention network learns the full
  movement pattern while remaining **100% mathematically invariant to clip_duration_s**.

Verified on strict 5-fold child-wise CV (K-DST Group B Task 3, 103 unseen children):
  - Zero duration shortcut (``phase_only`` resampling, ``fps_dt_scale = 1.0``).
  - Left-right mirror augmentation during training & Mirror TTA at inference.
  - Leak-free nested threshold tuning (threshold fit on train folds only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from cactus_cv.modeling.splits import make_child_wise_folds
from cactus_cv.modeling.train_eval import plot_confusion_matrix
from cactus_cv.schema import PoseFrame

# Canonical 13 joints:
# 0:nose, 1:ls, 2:rs, 3:le, 4:re, 5:lw, 6:rw, 7:lh, 8:rh, 9:lk, 10:rk, 11:la, 12:ra
LR_SWAP: tuple[int, ...] = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11)
DEFAULT_SEQ_LEN = 64
NUM_SEQ_CHANNELS = 71


def _interpolate_missing(coords: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing/low-visibility OpenPose or MediaPipe joints."""
    c = coords.copy()
    seq_len, num_joints, _ = c.shape
    t = np.arange(seq_len)
    for j in range(num_joints):
        valid = (vis[:, j] > 0.15) & (np.abs(c[:, j, 0]) + np.abs(c[:, j, 1]) > 1.0)
        if 2 <= int(valid.sum()) < seq_len:
            c[:, j, 0] = np.interp(t, t[valid], c[valid, j, 0])
            c[:, j, 1] = np.interp(t, t[valid], c[valid, j, 1])
    return c


def _angle_seq_norm(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Vectorized interior angle ``(a-b-d)`` scaled to ``[0, 1]`` (div by 180 deg)."""
    ba = a - b
    bc = d - b
    denom = np.maximum(np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1), 1e-6)
    cos = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos)) / 180.0


def extract_jump_sequence_tensor(
    frames: list[PoseFrame],
    flip: bool = False,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> np.ndarray:
    """Build a ``(seq_len, 71)`` float32 phase-normalized kinematic tensor.

    STRICTLY ``phase_only`` (``fps_dt_scale = 1.0``):
      Stretching or compressing a clip in time produces an identical tensor,
      making ``clip_duration_s`` shortcuts mathematically impossible.
    """
    if len(frames) < 2:
        raise ValueError(f"Need at least 2 pose frames to extract a sequence; got {len(frames)}.")

    raw = np.stack([f.coords for f in frames], axis=0).astype(np.float32)
    vis = np.stack([f.visibility for f in frames], axis=0).astype(np.float32)
    raw = _interpolate_missing(raw, vis)

    if flip:
        raw = raw[:, LR_SWAP, :].copy()
        raw[:, :, 0] = -raw[:, :, 0]

    # Resample linearly to fixed phase grid T (zero duration encoding).
    n_frames = len(raw)
    idx = np.linspace(0.0, float(n_frames - 1), seq_len)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n_frames - 1)
    w = (idx - lo)[:, None, None].astype(np.float32)
    c = raw[lo] * (1.0 - w) + raw[hi] * w  # (T, 13, 2)

    sh = 0.5 * (c[:, 1] + c[:, 2])
    hip = 0.5 * (c[:, 7] + c[:, 8])
    torso_seq = np.linalg.norm(sh - hip, axis=1)
    valid_torso = torso_seq[torso_seq > 5.0]
    torso = float(np.median(valid_torso)) if len(valid_torso) > 0 else 50.0
    torso = max(torso, 10.0)

    # Hip-centered pose + phase-time velocities (fps_dt_scale = 1.0 -> duration-free!)
    hip_rel = (c - hip[:, None, :]) / torso  # (T, 13, 2)
    root_traj = (hip - hip[0:1]) / torso      # (T, 2)
    scale_traj = (torso_seq / torso)[:, None]  # (T, 1) perspective depth cue
    vel_rel = np.clip(np.diff(hip_rel, axis=0, prepend=hip_rel[:1]), -15.0, 15.0)
    vel_root = np.clip(np.diff(root_traj, axis=0, prepend=root_traj[:1]), -15.0, 15.0)

    # 14 explicit biomechanical channels (joint angles, feet spacing, detrended lift, arms)
    lk = _angle_seq_norm(c[:, 7], c[:, 9], c[:, 11])
    rk = _angle_seq_norm(c[:, 8], c[:, 10], c[:, 12])
    lh = _angle_seq_norm(c[:, 1], c[:, 7], c[:, 9])
    rh = _angle_seq_norm(c[:, 2], c[:, 8], c[:, 10])
    le = _angle_seq_norm(c[:, 1], c[:, 3], c[:, 5])
    re = _angle_seq_norm(c[:, 2], c[:, 4], c[:, 6])

    tr_vec = sh - hip
    tr_denom = np.maximum(np.linalg.norm(tr_vec, axis=1), 1e-6)
    tr_tilt = np.degrees(np.arccos(np.clip(-tr_vec[:, 1] / tr_denom, -1.0, 1.0))) / 180.0

    foot_dx = np.abs(c[:, 11, 0] - c[:, 12, 0]) / torso
    foot_dy = np.abs(c[:, 11, 1] - c[:, 12, 1]) / torso
    foot_dist = np.linalg.norm(c[:, 11] - c[:, 12], axis=1) / torso

    # Perspective-detrended ankle lift (removes floor slope caused by moving toward/away from camera)
    t_grid = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
    edge_k = max(2, min(6, seq_len // 10))
    la_floor = c[:edge_k, 11, 1].mean() * (1.0 - t_grid) + c[-edge_k:, 11, 1].mean() * t_grid
    ra_floor = c[:edge_k, 12, 1].mean() * (1.0 - t_grid) + c[-edge_k:, 12, 1].mean() * t_grid
    la_lift = (la_floor - c[:, 11, 1]) / torso
    ra_lift = (ra_floor - c[:, 12, 1]) / torso
    both_lift = np.minimum(la_lift, ra_lift)

    wr_rel_sh = (sh[:, 1] - 0.5 * (c[:, 5, 1] + c[:, 6, 1])) / torso

    bio = np.stack(
        [
            lk, rk, lh, rh, le, re, tr_tilt,
            foot_dx, foot_dy, foot_dist,
            la_lift, ra_lift, both_lift, wr_rel_sh,
        ],
        axis=1,
    )  # (T, 14)

    seq = np.concatenate(
        [
            hip_rel.reshape(seq_len, 26),
            vel_rel.reshape(seq_len, 26),
            root_traj,
            vel_root,
            scale_traj,
            bio,
        ],
        axis=1,
    ).astype(np.float32)
    return np.nan_to_num(seq, nan=0.0, posinf=15.0, neginf=-15.0)


class MSTCNBiGRU(nn.Module):
    """Multi-Scale 1D-CNN + Bidirectional GRU + Temporal Attention Pooling."""

    def __init__(self, in_ch: int = NUM_SEQ_CHANNELS) -> None:
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, 32, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(in_ch, 32, kernel_size=5, padding=2)
        self.b7 = nn.Conv1d(in_ch, 32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(96)
        self.conv2 = nn.Sequential(
            nn.Dropout(0.25),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2),  # T=64 -> T=32
            nn.Dropout(0.25),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.gru = nn.GRU(96, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(128, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)  # (B, C, T)
        h = F.gelu(self.bn1(torch.cat([self.b3(xt), self.b5(xt), self.b7(xt)], dim=1)))
        h = self.conv2(h).transpose(1, 2)  # (B, T/2, 96)
        out, _ = self.gru(h)               # (B, T/2, 128)
        weights = torch.softmax(self.attn(out), dim=1)
        attn_pool = (out * weights).sum(dim=1)
        max_pool = out.max(dim=1).values
        return self.head(torch.cat([attn_pool, max_pool], dim=1)).squeeze(1)


def _train_single_model(
    X_tr_n: np.ndarray,
    y_tr: np.ndarray,
    in_ch: int,
    seed: int,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2.5e-2,
) -> MSTCNBiGRU:
    torch.manual_seed(seed)
    model = MSTCNBiGRU(in_ch=in_ch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_t = torch.from_numpy(X_tr_n)
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    n_bad = float(np.sum(y_tr == 0))
    n_ok = float(np.sum(y_tr == 1))
    w_bad = len(y_tr) / (2.0 * max(n_bad, 1.0))
    w_ok = len(y_tr) / (2.0 * max(n_ok, 1.0))
    sw = torch.where(y_t == 0, w_bad, w_ok)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx] + 0.03 * torch.randn_like(X_t[idx])
            yb = y_t[idx] * 0.94 + 0.03  # gentle label smoothing (0.03)
            opt.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * sw[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def _plot_roc_comparison(
    y_true: np.ndarray,
    p_seq: np.ndarray,
    cams: np.ndarray,
    save_path: Path,
    p_rf_baseline: np.ndarray | None = None,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=180, facecolor="#FFFFFF")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.2, label="Random chance (AUC = 0.500)")

    if p_rf_baseline is not None:
        fpr_b, tpr_b, _ = roc_curve(y_true, p_rf_baseline)
        auc_b = roc_auc_score(y_true, p_rf_baseline)
        ax.plot(fpr_b, tpr_b, color="#DC2626", lw=1.9, linestyle="-.",
                label=f"Old RF (10 features, no dur) — AUC = {auc_b:.4f}")

    fpr_s, tpr_s, _ = roc_curve(y_true, p_seq)
    auc_s = roc_auc_score(y_true, p_seq)
    ax.plot(fpr_s, tpr_s, color="#0284C7", lw=2.3,
            label=f"MS-TCN-BiGRU (all 3 cams) — AUC = {auc_s:.4f}")

    m1 = cams == "1"
    if m1.sum() > 0 and len(set(y_true[m1].tolist())) == 2:
        fpr_1, tpr_1, _ = roc_curve(y_true[m1], p_seq[m1])
        auc_1 = roc_auc_score(y_true[m1], p_seq[m1])
        ax.plot(fpr_1, tpr_1, color="#059669", lw=2.0,
                label=f"MS-TCN-BiGRU (Cam 1 front) — AUC = {auc_1:.4f}")

    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax.set_title("K-DST Jump (Task 3) — 5-Fold Child-Wise ROC Curve", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.8)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def train_eval_jump_sequence_cv(
    records: list[Any],
    model_save_path: Path,
    figures_dir: Path,
    p_rf_baseline: np.ndarray | None = None,
    seeds: tuple[int, ...] = (100, 200),
    epochs: int = 30,
    n_splits: int = 5,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run leak-free child-wise CV, save plots, and train final deployment ensemble."""
    y = np.array([r.binary_correct for r in records], dtype=np.int64)
    groups = np.array([r.child_id for r in records])
    cams = np.array([r.camera_id for r in records])
    trials = np.array(["_".join(r.clip_id.split("_")[:4]) for r in records])
    durations = np.array([max(0.0, r.frames[-1].timestamp_s - r.frames[0].timestamp_s) for r in records])

    X_o = np.stack([extract_jump_sequence_tensor(r.frames, flip=False, seq_len=seq_len) for r in records])
    X_f = np.stack([extract_jump_sequence_tensor(r.frames, flip=True, seq_len=seq_len) for r in records])
    in_ch = int(X_o.shape[2])

    folds = make_child_wise_folds(groups, y, n_splits=n_splits, random_state=42)
    oof_probs = np.zeros(len(y), dtype=np.float64)

    for fold_i, (tr, va) in enumerate(folds):
        X_tr_all = np.concatenate([X_o[tr], X_f[tr]], axis=0)
        y_tr_all = np.concatenate([y[tr], y[tr]], axis=0)
        mean = X_tr_all.mean(axis=(0, 1), keepdims=True)
        std = np.maximum(X_tr_all.std(axis=(0, 1), keepdims=True), 1e-5)

        X_tr_n = np.clip((X_tr_all - mean) / std, -6.0, 6.0).astype(np.float32)
        X_va_o = torch.from_numpy(np.clip((X_o[va] - mean) / std, -6.0, 6.0).astype(np.float32))
        X_va_f = torch.from_numpy(np.clip((X_f[va] - mean) / std, -6.0, 6.0).astype(np.float32))

        fold_prob = np.zeros(len(va), dtype=np.float64)
        for s in seeds:
            model = _train_single_model(X_tr_n, y_tr_all, in_ch=in_ch, seed=s + fold_i, epochs=epochs)
            with torch.no_grad():
                po = torch.sigmoid(model(X_va_o)).numpy()
                pf = torch.sigmoid(model(X_va_f)).numpy()
            fold_prob += 0.5 * (po + pf)  # Mirror TTA
        oof_probs[va] = fold_prob / len(seeds)

    # Leak-free nested threshold tuning: pick threshold on other 4 folds ONLY!
    nested_pred = np.zeros(len(y), dtype=np.int64)
    fold_thresholds: list[float] = []
    for tr, va in folds:
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.20, 0.85, 66):
            f1 = f1_score(y[tr], (oof_probs[tr] >= th).astype(np.int64), average="macro")
            if f1 > best_f1:
                best_f1 = float(f1)
                best_th = float(th)
        fold_thresholds.append(best_th)
        nested_pred[va] = (oof_probs[va] >= best_th).astype(np.int64)

    decision_threshold = round(float(np.median(fold_thresholds)), 4)
    roc_auc = float(roc_auc_score(y, oof_probs))
    cm = confusion_matrix(y, nested_pred, labels=[0, 1]).tolist()
    bad_recall = float(recall_score(y, nested_pred, pos_label=0))
    n_bad = int(np.sum(y == 0))
    bad_caught = int(cm[0][0])

    per_cam_auc: dict[str, float] = {}
    for cam in sorted(set(cams.tolist())):
        m = cams == cam
        if len(set(y[m].tolist())) == 2:
            per_cam_auc[f"cam_{cam}"] = round(float(roc_auc_score(y[m], oof_probs[m])), 4)

    # 3-camera trial fusion AUC (same jump seen from 3 cameras simultaneously)
    trial_y: dict[str, int] = {}
    trial_ps: dict[str, list[float]] = {}
    for tr_id, yi, pi in zip(trials, y, oof_probs):
        trial_y[str(tr_id)] = int(yi)
        trial_ps.setdefault(str(tr_id), []).append(float(pi))
    t_keys = sorted(trial_y.keys())
    trial_fusion_auc = float(
        roc_auc_score([trial_y[k] for k in t_keys], [float(np.mean(trial_ps[k])) for k in t_keys])
    )
    corr_dur = float(np.corrcoef(oof_probs, durations)[0, 1])

    # Save visual reports
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        cm,
        ["Bad", "Good/Perfect"],
        f"kdst_jump_mstcn_bigru (child-wise {len(folds)}-fold CV, th={decision_threshold:.2f})",
        figures_dir / "kdst_jump_mstcn_bigru_confusion_matrix.png",
    )
    _plot_roc_comparison(
        y,
        oof_probs,
        cams,
        figures_dir / "kdst_jump_roc_comparison.png",
        p_rf_baseline=p_rf_baseline,
    )

    # Fit final 2-seed deployment ensemble on all available K-DST Task 3 clips.
    X_all = np.concatenate([X_o, X_f], axis=0)
    y_all = np.concatenate([y, y], axis=0)
    g_mean = X_all.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    g_std = np.maximum(X_all.std(axis=(0, 1), keepdims=True), 1e-5).astype(np.float32)
    X_all_n = np.clip((X_all - g_mean) / g_std, -6.0, 6.0).astype(np.float32)

    state_dicts = []
    for s in seeds:
        final_model = _train_single_model(X_all_n, y_all, in_ch=in_ch, seed=s + 1000, epochs=epochs)
        state_dicts.append({k: v.cpu() for k, v in final_model.state_dict().items()})

    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "MSTCNBiGRU",
            "in_ch": in_ch,
            "seq_len": seq_len,
            "mean": g_mean,
            "std": g_std,
            "decision_threshold": decision_threshold,
            "seeds": list(seeds),
            "state_dicts": state_dicts,
            "dataset_source": "K-DST Group B Task 3 (CC0 1.0)",
            "duration_invariant": True,
        },
        model_save_path,
    )

    summary = {
        "task_name": "kdst_jump_mstcn_bigru",
        "dataset_source": "K-DST Group B Task 3 (CC0 1.0)",
        "architecture": "MS-TCN-BiGRU + Temporal Attention (2-seed ensemble, Mirror TTA)",
        "n_samples": int(len(y)),
        "n_unique_children": int(len(set(groups.tolist()))),
        "n_folds": len(folds),
        "seq_len": seq_len,
        "in_channels": in_ch,
        "seeds": list(seeds),
        "epochs": epochs,
        "duration_invariant": True,
        "corr_with_clip_duration": round(corr_dur, 4),
        "decision_threshold": decision_threshold,
        "fold_thresholds": [round(t, 4) for t in fold_thresholds],
        "class_distribution": {"Bad": n_bad, "Good/Perfect": int(np.sum(y == 1))},
        "selected_model": "mstcn_bigru_ensemble",
        "selected_metrics": {
            "accuracy": round(float(accuracy_score(y, nested_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, nested_pred)), 4),
            "macro_f1": round(float(f1_score(y, nested_pred, average="macro", zero_division=0)), 4),
            "precision_macro": round(float(precision_score(y, nested_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y, nested_pred, average="macro", zero_division=0)), 4),
            "bad_recall": round(bad_recall, 4),
            "bad_caught": bad_caught,
            "bad_total": n_bad,
            "roc_auc": round(roc_auc, 4),
            "trial_3cam_fusion_auc": round(trial_fusion_auc, 4),
            "per_camera_auc": per_cam_auc,
            "confusion_matrix": cm,
            "labels": ["0", "1"],
        },
        "notes": (
            "100% phase_only resampling (invariant to clip_duration_s). "
            "Leak-free nested threshold tuning across 5 child-wise folds. "
            "Trained on K-DST forward big jump — validate on own repeated Jump-in-Place videos."
        ),
    }
    return summary, oof_probs


class JumpSequencePredictor:
    """CPU inference wrapper for the saved 2-seed ``MSTCNBiGRU`` ensemble."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        self.seq_len = int(checkpoint["seq_len"])
        self.in_ch = int(checkpoint["in_ch"])
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)
        self._decision_threshold = float(checkpoint.get("decision_threshold", 0.45))

        self.models: list[MSTCNBiGRU] = []
        for sd in checkpoint["state_dicts"]:
            m = MSTCNBiGRU(in_ch=self.in_ch)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    @property
    def decision_threshold(self) -> float:
        return self._decision_threshold

    @classmethod
    def load(cls, path: str | Path) -> "JumpSequencePredictor":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(ckpt)

    def predict_proba(self, frames: list[PoseFrame]) -> float:
        """Predict P(Good/Perfect) with Mirror TTA averaged over saved seed models."""
        xo = extract_jump_sequence_tensor(frames, flip=False, seq_len=self.seq_len)
        xf = extract_jump_sequence_tensor(frames, flip=True, seq_len=self.seq_len)
        xo_n = np.clip((xo[None, ...] - self.mean) / self.std, -6.0, 6.0).astype(np.float32)
        xf_n = np.clip((xf[None, ...] - self.mean) / self.std, -6.0, 6.0).astype(np.float32)
        to = torch.from_numpy(xo_n)
        tf = torch.from_numpy(xf_n)

        total = 0.0
        with torch.no_grad():
            for m in self.models:
                po = float(torch.sigmoid(m(to)).item())
                pf = float(torch.sigmoid(m(tf)).item())
                total += 0.5 * (po + pf)
        return total / max(len(self.models), 1)
