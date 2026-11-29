"""Trực quan hóa dữ liệu và kết quả: nhãn, đường cong huấn luyện, so sánh mô hình, ROC/PR,
ma trận nhầm lẫn, ví dụ dự đoán, ablation và đo tốc độ AMP.

Trong notebook Colab: `from ptbxl_ecg import viz` rồi gọi từng hàm (mỗi hàm trả về một Figure,
và lưu PNG vào `out_dir` nếu được truyền).

Chạy cục bộ chỉ với log CSV (không cần runs/ hay dữ liệu):
    python -m ptbxl_ecg.viz --log-csv logs/experiments.csv --out-dir results/figures
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import optimizer_of
from .data import FS, LEAD_NAMES, SUPERCLASSES, split_indices

MODEL_ORDER = ["baseline_lr", "baseline_rf", "cnn_simple", "resnet1d", "cnn_attn", "gru", "lstm"]
MODEL_LABEL = {"baseline_lr": "LR (thủ công)", "baseline_rf": "RF (thủ công)", "cnn_simple": "SimpleCNN",
               "resnet1d": "ResNet1D", "cnn_attn": "CNN+Attention", "gru": "BiGRU", "lstm": "BiLSTM"}
COLORS = {"baseline_lr": "#9ca3af", "baseline_rf": "#6b7280", "cnn_simple": "#f59e0b", "resnet1d": "#2563eb",
          "cnn_attn": "#7c3aed", "gru": "#dc2626", "lstm": "#059669"}


# --------------------------------------------------------------------------- #
# Tiện ích
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib.pyplot as plt
    return plt


def _label(m: str) -> str:
    return MODEL_LABEL.get(m, m)


def _color(m: str) -> str:
    return COLORS.get(m, "#111827")


def _order(models) -> list[str]:
    s = set(models)
    return [m for m in MODEL_ORDER if m in s] + sorted(s - set(MODEL_ORDER))


def _save(fig, out_dir, name):
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(out_dir) / name, dpi=150, bbox_inches="tight")
    return fig


def clean_log(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ lượt 'dev', giữ lần chạy cuối của mỗi run_name, chuẩn hóa kiểu cột leads/aug."""
    df = df[df["group"] != "dev"].drop_duplicates("run_name", keep="last").copy()
    df["leads"] = df["leads"].astype(str)
    df["aug"] = pd.to_numeric(df["aug"]).astype(int)
    df["optimizer"] = optimizer_of(df)
    return df


def pick_ablation_model(df: pd.DataFrame) -> str:
    """Cùng quy tắc với notebook: mô hình nhóm main (trừ cnn_simple) có val AUC trung bình cao nhất."""
    m = df[(df["group"] == "main") & (df["model"] != "cnn_simple")]
    return str(m.groupby("model")["val_auc"].mean().idxmax())


# --------------------------------------------------------------------------- #
# 1. Dữ liệu
# --------------------------------------------------------------------------- #
def plot_label_stats(Y: np.ndarray, out_dir=None):
    """(a) số bản ghi mỗi lớp, (b) số nhãn mỗi bản ghi, (c) đồng xuất hiện giữa các lớp."""
    plt = _plt()
    Y = np.asarray(Y).astype(int)
    n, cnt = len(Y), Y.sum(0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1.1, 0.9, 1.1]})

    ax = axes[0]
    ax.bar(SUPERCLASSES, cnt, color="#2563eb")
    for i, v in enumerate(cnt):
        ax.text(i, v, f"{v:,}\n({v / n:.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, cnt.max() * 1.22)
    ax.set_title(f"(a) Số bản ghi có mỗi nhãn (tổng {n:,} bản ghi)")
    ax.set_ylabel("Số bản ghi")

    ax = axes[1]
    k, c = np.unique(Y.sum(1), return_counts=True)
    ax.bar(k.astype(str), c, color="#f59e0b")
    for x, v in zip(k.astype(str), c):
        ax.text(x, v, f"{v / n:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, c.max() * 1.15)
    ax.set_title("(b) Số nhãn trên một bản ghi (đa nhãn)")
    ax.set_xlabel("Số nhãn")

    ax = axes[2]
    cond = (Y.T @ Y) / np.maximum(cnt[:, None], 1)
    im = ax.imshow(cond, cmap="Reds", vmin=0, vmax=1)
    for i in range(len(SUPERCLASSES)):
        for j in range(len(SUPERCLASSES)):
            ax.text(j, i, f"{cond[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if cond[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(SUPERCLASSES)), SUPERCLASSES)
    ax.set_yticks(range(len(SUPERCLASSES)), SUPERCLASSES)
    ax.set_title("(c) Trong các bản ghi có nhãn hàng,\nbao nhiêu % cũng có nhãn cột")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return _save(fig, out_dir, "data_label_stats.png")


# --------------------------------------------------------------------------- #
# 2. So sánh mô hình (chỉ cần log CSV)
# --------------------------------------------------------------------------- #
def _main_and_baseline(df):
    return df[df["group"].isin(["main", "baseline"]) & (df["leads"] == "12")]


def plot_model_comparison(df: pd.DataFrame, out_dir=None):
    """Test macro-AUC theo mô hình (mỗi chấm một seed), AUC theo số tham số và theo thời gian huấn luyện."""
    plt = _plt()
    sub = _main_and_baseline(df)
    models = _order(sub["model"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(19, 5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    rng = np.random.default_rng(0)

    ax = axes[0]
    for i, m in enumerate(models):
        v = sub.loc[sub["model"] == m, "test_auc"].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color=_color(m), s=30, alpha=0.7, zorder=3)
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        ax.errorbar(i, v.mean(), yerr=sd, fmt="_", ms=28, mew=2.5, color="black", capsize=6, zorder=4)
        ax.text(i, v.max() + 0.004, f"{v.mean():.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(models)), [_label(m) for m in models], rotation=20)
    lo, hi = sub["test_auc"].min(), sub["test_auc"].max()
    ax.set_ylim(lo - 0.01, hi + 0.012)
    ax.set_ylabel("Test macro-AUC")
    ax.set_title("Test macro-AUC (chấm = 1 seed, gạch = trung bình ± std)")
    ax.grid(axis="y", alpha=0.3)

    g = sub.groupby("model").agg(auc=("test_auc", "mean"), params=("params", "first"),
                                 t=("train_time_s", "mean"), dev=("device", "first"))
    ax = axes[1]
    for m, r in g[g["params"] > 0].iterrows():
        ax.scatter(r.params, r.auc, s=90, color=_color(m), edgecolor="black", zorder=3)
        ax.annotate(_label(m), (r.params, r.auc), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Số tham số (thang log)")
    ax.set_ylabel("Test macro-AUC trung bình")
    ax.set_title("AUC theo kích thước mô hình")
    ax.grid(alpha=0.3)

    ax = axes[2]
    for m, r in g.iterrows():
        ax.scatter(r.t, r.auc, s=90, color=_color(m), edgecolor="black", zorder=3,
                   marker="s" if r.dev == "cpu" else "o")
        ax.annotate(_label(m), (r.t, r.auc), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("Thời gian huấn luyện một lượt (s)")
    ax.set_title("AUC theo thời gian (vuông = CPU, tròn = GPU)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_dir, "model_comparison.png")


def plot_per_class(df: pd.DataFrame, out_dir=None):
    """Bản đồ nhiệt AUC và F1 theo từng lớp (trung bình các seed, test fold 10)."""
    plt = _plt()
    sub = _main_and_baseline(df)
    models = _order(sub["model"].unique())
    g = sub.groupby("model").mean(numeric_only=True).loc[models]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(models) + 2))
    for ax, pre, title in [(axes[0], "auc_", "AUC theo lớp (test)"),
                           (axes[1], "f1_", "F1 theo lớp (test, ngưỡng chọn trên val)")]:
        M = g[[pre + c for c in SUPERCLASSES]].to_numpy(dtype=float)
        lo, hi = np.nanmin(M), np.nanmax(M)
        im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=lo, vmax=hi)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] < (lo + hi) / 2 else "black")
        ax.set_xticks(range(len(SUPERCLASSES)), SUPERCLASSES)
        ax.set_yticks(range(len(models)), [_label(m) for m in models])
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return _save(fig, out_dir, "per_class_heatmap.png")


def _dot_bars(ax, groups, color):
    """Cột trung bình ± std kèm chấm từng seed. groups = [(nhãn, mảng giá trị)]."""
    rng = np.random.default_rng(1)
    for i, (lab, v) in enumerate(groups):
        if len(v) == 0:
            continue
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        ax.bar(i, v.mean(), yerr=sd, color=color, alpha=0.35, capsize=6, edgecolor=color)
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(v)), v, color=color, s=28, zorder=3)
        ax.text(i, v.max() + 0.004, f"{v.mean():.3f}\n(n={len(v)})", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    vals = np.concatenate([g[1] for g in groups if len(g[1])])
    ax.set_ylim(vals.min() - 0.03, vals.max() + 0.02)
    ax.grid(axis="y", alpha=0.3)


def plot_ablation(df: pd.DataFrame, model: str, out_dir=None):
    """(a) số chuyển đạo 12 / limb6 / II, (b) augmentation bật / tắt, cùng một mô hình."""
    plt = _plt()
    base = df[(df["group"] == "main") & (df["model"] == model) & (df["leads"] == "12") & (df["aug"] == 1)]
    lead = df[(df["group"] == "leads") & (df["model"] == model)]
    aug0 = df[(df["group"] == "aug") & (df["model"] == model) & (df["aug"] == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    _dot_bars(axes[0], [("12 chuyển đạo", base["test_auc"].to_numpy()),
                        ("6 chuyển đạo chi", lead.loc[lead["leads"] == "limb6", "test_auc"].to_numpy()),
                        ("Chỉ chuyển đạo II", lead.loc[lead["leads"] == "II", "test_auc"].to_numpy())],
              _color(model))
    axes[0].set_title(f"(a) Số chuyển đạo, {_label(model)}")
    axes[0].set_ylabel("Test macro-AUC")
    _dot_bars(axes[1], [("Có augmentation", base["test_auc"].to_numpy()),
                        ("Không augmentation", aug0["test_auc"].to_numpy())], _color(model))
    axes[1].set_title(f"(b) Augmentation, {_label(model)}")
    fig.tight_layout()
    return _save(fig, out_dir, "ablation.png")


# --------------------------------------------------------------------------- #
# 3. Đường cong huấn luyện (cần runs/<run>/history.csv)
# --------------------------------------------------------------------------- #
def load_history(runs_dir, run_name):
    p = Path(runs_dir) / run_name / "history.csv"
    return pd.read_csv(p) if p.exists() else None


def plot_training_curves(runs_dir, df: pd.DataFrame, group="main", leads="12", aug=1, models=None,
                         out_dir=None, name="training_curves.png"):
    """Loss train/val, val macro-AUC và learning rate theo epoch. Đường đậm = seed nhỏ nhất."""
    plt = _plt()
    sub = df[(df["group"] == group) & (df["leads"] == str(leads)) & (df["aug"] == int(aug))
             & (df["params"] > 0)]
    models = _order(models or sub["model"].unique())
    panels = [("train_loss", "Loss train (BCE, có augmentation nếu bật)"), ("val_loss", "Loss val (BCE)"),
              ("val_auc", "Val macro-AUC (★ = epoch giữ lại làm checkpoint)"),
              ("lr", "Learning rate (OneCycleLR, tối đa 1e-3)")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.ravel()
    found, lr_done = 0, False
    for m in models:
        for i, r in enumerate(sub[sub["model"] == m].sort_values("seed").itertuples()):
            h = load_history(runs_dir, r.run_name)
            if h is None:
                continue
            found += 1
            kw = dict(color=_color(m), lw=2.2 if i == 0 else 1, alpha=0.95 if i == 0 else 0.35)
            for ax, (col, _) in zip(axes[:3], panels[:3]):
                ax.plot(h["epoch"], h[col], label=_label(m) if i == 0 else None, **kw)
            if not lr_done:  # lịch lr giống nhau cho mọi mô hình cùng số epoch
                axes[3].plot(h["epoch"], h["lr"], color="#111827", lw=2)
                lr_done = True
            b = h[h["epoch"] == int(r.best_epoch)]
            if len(b):
                axes[2].scatter(b["epoch"], b["val_auc"], marker="*", s=160, color=_color(m),
                                edgecolor="black", zorder=5)
    if not found:
        raise FileNotFoundError(f"Không thấy history.csv nào trong {runs_dir} cho nhóm {group}")
    from matplotlib.ticker import MaxNLocator
    for ax, (_, t) in zip(axes, panels):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0].legend()
    v = np.concatenate([load_history(runs_dir, r)["val_auc"].to_numpy()
                        for r in sub["run_name"] if load_history(runs_dir, r) is not None])
    axes[2].set_ylim(np.nanpercentile(v, 5) - 0.01, np.nanmax(v) + 0.005)  # bỏ vài epoch đầu quá thấp
    axes[3].ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    fig.suptitle("Đường đậm = seed đầu tiên, đường nhạt = các seed còn lại", y=1.0, fontsize=10)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def plot_aug_curves(runs_dir, df: pd.DataFrame, model: str, out_dir=None):
    """So sánh loss train/val khi bật và tắt augmentation (nhìn khoảng cách train-val để thấy học vẹt)."""
    plt = _plt()
    on = df[(df["group"] == "main") & (df["model"] == model) & (df["leads"] == "12") & (df["aug"] == 1)]
    off = df[(df["group"] == "aug") & (df["model"] == model) & (df["aug"] == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    found = 0
    for runs, lab, col in [(on, "Có aug", "#2563eb"), (off, "Không aug", "#dc2626")]:
        for i, r in enumerate(runs.sort_values("seed").itertuples()):
            h = load_history(runs_dir, r.run_name)
            if h is None:
                continue
            found += 1
            a = 0.95 if i == 0 else 0.3
            axes[0].plot(h["epoch"], h["train_loss"], color=col, ls="--", alpha=a,
                         label=f"{lab}: train" if i == 0 else None)
            axes[0].plot(h["epoch"], h["val_loss"], color=col, alpha=a, label=f"{lab}: val" if i == 0 else None)
            axes[1].plot(h["epoch"], h["val_auc"], color=col, alpha=a, label=lab if i == 0 else None)
    if not found:
        raise FileNotFoundError("Không thấy history.csv của các lượt bật/tắt augmentation")
    axes[0].set_title(f"Loss train (nét đứt) và val (nét liền), {_label(model)}")
    axes[1].set_title("Val macro-AUC")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "aug_curves.png")


OPT_LABEL = {"adamw": "AdamW (chính)", "adam": "Adam (không weight decay)", "sgd": "SGD + Nesterov"}
OPT_COLOR = {"adamw": "#dc2626", "adam": "#2563eb", "sgd": "#6b7280"}


def _opt_runs(df, model):
    """{optimizer: các dòng log} cho một mô hình, 12 chuyển đạo, có augmentation (AdamW lấy từ nhóm main)."""
    base = (df["model"] == model) & (df["leads"] == "12") & (df["aug"] == 1)
    out = {"adamw": df[base & (df["group"] == "main")]}
    for o in ("adam", "sgd"):
        out[o] = df[base & (df["group"] == "opt") & (df["optimizer"] == o)]
    return {k: v for k, v in out.items() if len(v)}


def plot_optimizers(runs_dir, df: pd.DataFrame, model: str, out_dir=None):
    """So sánh optimizer: (a) test macro-AUC, (b) loss train, (c) val macro-AUC theo epoch."""
    plt = _plt()
    groups = _opt_runs(df, model)
    if len(groups) < 2:
        raise ValueError(f"Chưa có lượt chạy nhóm opt cho {model}: chạy `ablation --group opt` trước")
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    rng = np.random.default_rng(2)
    for i, (o, rows) in enumerate(groups.items()):
        v = rows["test_auc"].to_numpy()
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        axes[0].bar(i, v.mean(), yerr=sd, color=OPT_COLOR[o], alpha=0.35, capsize=6, edgecolor=OPT_COLOR[o])
        axes[0].scatter(i + rng.uniform(-0.1, 0.1, len(v)), v, color=OPT_COLOR[o], s=28, zorder=3)
        axes[0].text(i, v.max() + 0.003, f"{v.mean():.3f}", ha="center", fontsize=9)
        for j, r in enumerate(rows.sort_values("seed").itertuples()):
            h = load_history(runs_dir, r.run_name) if runs_dir else None
            if h is None:
                continue
            kw = dict(color=OPT_COLOR[o], lw=2 if j == 0 else 1, alpha=0.95 if j == 0 else 0.35,
                      label=OPT_LABEL[o] if j == 0 else None)
            axes[1].plot(h["epoch"], h["train_loss"], **kw)
            axes[2].plot(h["epoch"], h["val_auc"], **kw)
    allv = pd.concat(groups.values())["test_auc"]
    axes[0].set_ylim(allv.min() - 0.02, allv.max() + 0.01)
    axes[0].set_xticks(range(len(groups)), [OPT_LABEL[o] for o in groups], rotation=10)
    axes[0].set_ylabel("Test macro-AUC")
    axes[0].set_title(f"(a) Test macro-AUC, {_label(model)}")
    axes[1].set_title("(b) Loss train theo epoch")
    axes[2].set_title("(c) Val macro-AUC theo epoch")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.grid(alpha=0.3)
    for ax in axes[1:]:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "optimizers.png")


def load_steps(runs_dir, run_name):
    p = Path(runs_dir) / run_name / "steps.csv"
    return pd.read_csv(p) if p.exists() else None


def plot_step_stats(runs_dir, runs: dict, out_dir=None, smooth: int = 25, name="step_stats.png"):
    """Theo từng bước huấn luyện: loss, chuẩn gradient trước khi cắt, hệ số scale của AMP, learning rate.

    `runs` = {nhãn hiển thị: run_name}; chỉ vẽ các lượt có steps.csv (lượt chạy sau khi train.py ghi log theo bước).
    """
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6))
    axes = axes.ravel()
    cmap = plt.get_cmap("tab10")
    found = 0
    for i, (lab, run) in enumerate(runs.items()):
        s = load_steps(runs_dir, run)
        if s is None or s.empty:
            continue
        found += 1
        c = cmap(i % 10)
        axes[0].plot(s["step"], s["loss"], color=c, alpha=0.15, lw=0.6)
        axes[0].plot(s["step"], s["loss"].rolling(smooth, min_periods=1).mean(), color=c, lw=1.8, label=lab)
        g = s["grad_norm"].where(np.isfinite(s["grad_norm"]))
        axes[1].plot(s["step"], g, color=c, alpha=0.2, lw=0.6)
        axes[1].plot(s["step"], g.rolling(smooth, min_periods=1).median(), color=c, lw=1.8,
                     label=f"{lab}: {s['clipped'].mean():.0%} bước bị cắt")
        axes[2].step(s["step"], s["amp_scale"], where="post", color=c, lw=1.6,
                     label=f"{lab}: {int(s['skipped'].sum())} bước bỏ qua (tràn số)")
        sk = s[s["skipped"] == 1]
        axes[2].scatter(sk["step"], sk["amp_scale"], color=c, marker="x", s=30, zorder=3)
        axes[3].plot(s["step"], s["lr"], color=c, lw=1.6, label=lab)
    if not found:
        raise FileNotFoundError("Chưa có steps.csv: chỉ các lượt chạy với train.py mới (có log theo bước) mới có")
    axes[1].axhline(1.0, color="black", ls="--", lw=1)
    axes[1].text(0.01, 1.05, "ngưỡng cắt = 1,0", transform=axes[1].get_yaxis_transform(), fontsize=9)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log", base=2)
    titles = [f"Loss train theo bước (đậm = trung bình trượt {smooth} bước)",
              "Chuẩn gradient TRƯỚC khi cắt (đã unscale, thang log)",
              "Hệ số scale của AMP (GradScaler, thang log2; × = bước bị bỏ qua)",
              "Learning rate theo bước (OneCycleLR)"]
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.set_xlabel("bước")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, name)


# --------------------------------------------------------------------------- #
# 4. Kết quả trên tập test (cần preds_test.npy và dữ liệu đã xử lý)
# --------------------------------------------------------------------------- #
def load_test_set(data_dir):
    """X (tín hiệu gốc, chưa chuẩn hóa, để vẽ) và Y của fold 10, đúng thứ tự với preds_test.npy."""
    d = Path(data_dir)
    idx = split_indices(np.load(d / "folds.npy"))["test"]
    X = np.load(d / "X.npy", mmap_mode="r")
    return np.asarray(X[idx]), np.load(d / "Y.npy")[idx].astype(int)


def load_preds(runs_dir, run_name, split="test"):
    """Xác suất đã lưu và ngưỡng theo lớp (chọn trên val) của một lượt chạy."""
    d = Path(runs_dir) / run_name
    p = np.load(d / f"preds_{split}.npy")
    thr = np.asarray(json.loads((d / "test_metrics.json").read_text())["thresholds"])
    return p, thr


def plot_roc_pr(y: np.ndarray, preds: dict, out_dir=None):
    """Đường ROC (hàng trên) và Precision-Recall (hàng dưới) cho từng lớp, nhiều mô hình chồng nhau."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    plt = _plt()
    fig, axes = plt.subplots(2, len(SUPERCLASSES), figsize=(23, 9))
    for k, c in enumerate(SUPERCLASSES):
        yk = y[:, k]
        if yk.min() == yk.max():
            continue
        for name, p in preds.items():
            fpr, tpr, _ = roc_curve(yk, p[:, k])
            axes[0, k].plot(fpr, tpr, color=_color(name), lw=1.6,
                            label=f"{_label(name)} {roc_auc_score(yk, p[:, k]):.3f}")
            pr, rc, _ = precision_recall_curve(yk, p[:, k])
            axes[1, k].plot(rc, pr, color=_color(name), lw=1.6,
                            label=f"{_label(name)} AP {average_precision_score(yk, p[:, k]):.3f}")
        axes[0, k].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[1, k].axhline(yk.mean(), color="k", ls="--", lw=0.8)  # đoán ngẫu nhiên = tỉ lệ dương
        axes[0, k].set_title(f"ROC: {c} (dương {int(yk.sum())}/{len(yk)})")
        axes[1, k].set_title(f"Precision-Recall: {c}")
        axes[0, k].set_xlabel("Tỉ lệ dương tính giả (1 - độ đặc hiệu)")
        axes[1, k].set_xlabel("Recall (độ nhạy)")
        axes[0, k].legend(fontsize=8, loc="lower right")
        axes[1, k].legend(fontsize=8, loc="lower left")
        for ax in axes[:, k]:
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Tỉ lệ dương tính thật (độ nhạy)")
    axes[1, 0].set_ylabel("Precision")
    fig.tight_layout()
    return _save(fig, out_dir, "roc_pr_curves.png")


def plot_confusion(y: np.ndarray, p: np.ndarray, thr: np.ndarray, title="", out_dir=None,
                   name="confusion_matrices.png"):
    """Ma trận nhầm lẫn 2x2 cho từng lớp với ngưỡng riêng (dự đoán dương khi p >= ngưỡng)."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(SUPERCLASSES), figsize=(21, 4.6))
    for k, (c, ax) in enumerate(zip(SUPERCLASSES, axes)):
        yt, yp = y[:, k].astype(int), (p[:, k] >= thr[k]).astype(int)
        cm = np.array([[np.sum((yt == 0) & (yp == 0)), np.sum((yt == 0) & (yp == 1))],
                       [np.sum((yt == 1) & (yp == 0)), np.sum((yt == 1) & (yp == 1))]])
        rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=11,
                        color="white" if rate[i, j] > 0.6 else "black")
        (tn, fp), (fn, tp) = cm
        sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ax.set_title(f"{c} (ngưỡng {thr[k]:.2f})\nnhạy {sens:.2f} · đặc hiệu {spec:.2f} · F1 {f1:.2f}",
                     fontsize=10)
        ax.set_xticks([0, 1], ["Âm", "Dương"])
        ax.set_yticks([0, 1], ["Âm", "Dương"])
        ax.set_xlabel("Dự đoán")
        if k == 0:
            ax.set_ylabel("Thực tế")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def plot_prediction_examples(X: np.ndarray, y: np.ndarray, p: np.ndarray, thr: np.ndarray, lead: int = 1,
                             n_wrong: int = 3, seed: int = 0, title="", out_dir=None):
    """Một số bản ghi test: tín hiệu (mặc định chuyển đạo II) và xác suất mô hình gán cho 5 lớp.

    Hàng 'Đúng': mỗi lớp một bản ghi chỉ có đúng nhãn đó và mô hình đoán đúng hoàn toàn.
    Hàng 'Sai': các bản ghi mô hình sai nhiều nhất (tổng |xác suất - nhãn| lớn nhất).
    """
    plt = _plt()
    yt = y.astype(int)
    pred = (p >= thr).astype(int)
    exact = (pred == yt).all(1)
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(SUPERCLASSES)):
        cand = np.where(exact & (yt[:, k] == 1) & (yt.sum(1) == 1))[0]
        if len(cand):
            rows.append((int(rng.choice(cand)), "Đúng"))
    rows += [(int(i), "Sai") for i in np.argsort(-np.abs(p - yt).sum(1))[:n_wrong]]
    t = np.arange(X.shape[-1]) / FS
    fig = plt.figure(figsize=(17, 2.1 * len(rows) + 0.6))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[4.2, 1.3], hspace=0.65, wspace=0.12)
    for r, (i, tag) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(t, X[i, lead], lw=0.7, color="#111827")
        true = ", ".join(c for c, v in zip(SUPERCLASSES, yt[i]) if v) or "không"
        guess = ", ".join(c for c, v in zip(SUPERCLASSES, pred[i]) if v) or "không"
        ax.set_title(f"[{tag}] bản ghi test #{i}   Thật: {true}   Dự đoán: {guess}", loc="left", fontsize=10,
                     color="#15803d" if tag == "Đúng" else "#b91c1c")
        ax.set_xlim(0, t[-1])
        ax.set_ylabel(LEAD_NAMES[lead], rotation=0, labelpad=14)  # xoay dọc thì "II" trông như "="
        if r == len(rows) - 1:
            ax.set_xlabel("Thời gian (s)")
        bx = fig.add_subplot(gs[r, 1])
        bx.barh(range(len(SUPERCLASSES)), p[i], color=["#16a34a" if v else "#9ca3af" for v in yt[i]])
        bx.scatter(thr, range(len(SUPERCLASSES)), marker="|", s=220, color="#dc2626", zorder=3)
        bx.set_xlim(0, 1)
        bx.set_yticks(range(len(SUPERCLASSES)), SUPERCLASSES, fontsize=8)
        bx.invert_yaxis()
        if r == 0:
            bx.set_title("Xác suất (xanh = nhãn thật,\nvạch đỏ = ngưỡng)", fontsize=9)
    if title:
        fig.suptitle(title, y=1.0)
    return _save(fig, out_dir, "prediction_examples.png")


# --------------------------------------------------------------------------- #
# 5. Đo tốc độ và bộ nhớ của AMP (cần GPU)
# --------------------------------------------------------------------------- #
def benchmark_amp(model_names, n_steps: int = 30, warmup: int = 5, batch_size: int = 128,
                  seq_len: int = 1000) -> pd.DataFrame:
    """Đo ms/bước và bộ nhớ GPU đỉnh khi huấn luyện float32 so với AMP (float16), cùng một bước như train.py.

    Dữ liệu là tensor ngẫu nhiên: thời gian một bước không phụ thuộc giá trị tín hiệu.
    """
    import torch
    import torch.nn as nn

    from .models import build_model
    if not torch.cuda.is_available():
        raise RuntimeError("AMP chỉ có ý nghĩa trên GPU: hãy bật GPU trong Colab")
    dev = torch.device("cuda")
    x = torch.randn(batch_size, 12, seq_len, device=dev)
    y = (torch.rand(batch_size, len(SUPERCLASSES), device=dev) < 0.3).float()
    rows = []
    for name in model_names:
        for amp in (False, True):
            torch.manual_seed(0)
            model = build_model(name, in_ch=12, n_classes=len(SUPERCLASSES), seq_len=seq_len).to(dev).train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            loss_fn = nn.BCEWithLogitsLoss()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for it in range(warmup + n_steps):
                if it == warmup:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", enabled=amp):
                    loss = loss_fn(model(x).float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            torch.cuda.synchronize()
            rows.append({"model": name, "amp": amp, "ms_per_step": (time.perf_counter() - t0) / n_steps * 1000,
                         "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20})
            del model, opt
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def plot_amp(bench: pd.DataFrame, out_dir=None):
    """Cột ms/bước và bộ nhớ đỉnh: float32 so với AMP, kèm hệ số tăng tốc."""
    plt = _plt()
    models = _order(bench["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    w = 0.38
    for ax, col, ylab in [(axes[0], "ms_per_step", "ms / bước (batch 128)"),
                          (axes[1], "peak_mem_mb", "Bộ nhớ GPU đỉnh (MB)")]:
        for j, (amp, lab, colr) in enumerate([(False, "float32", "#9ca3af"), (True, "AMP float16", "#dc2626")]):
            v = [bench.loc[(bench["model"] == m) & (bench["amp"] == amp), col].iloc[0] for m in models]
            ax.bar(np.arange(len(models)) + (j - 0.5) * w, v, w, label=lab, color=colr)
        for i, m in enumerate(models):
            a = bench.loc[(bench["model"] == m) & (~bench["amp"]), col].iloc[0]
            b = bench.loc[(bench["model"] == m) & (bench["amp"]), col].iloc[0]
            ax.text(i, max(a, b) * 1.02, f"×{a / b:.2f}" if col == "ms_per_step" else f"{b / a:.0%}",
                    ha="center", fontsize=9)
        ax.set_xticks(range(len(models)), [_label(m) for m in models])
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    axes[0].set_title("Thời gian một bước huấn luyện (số trên cột = tăng tốc nhờ AMP)")
    axes[1].set_title("Bộ nhớ đỉnh (số trên cột = AMP so với float32)")
    fig.tight_layout()
    return _save(fig, out_dir, "amp_benchmark.png")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--log-csv", default="logs/experiments.csv")
    ap.add_argument("--out-dir", default="results/figures")
    ap.add_argument("--ablation-model", default=None, help="mặc định: tự chọn theo val AUC như notebook")
    ap.add_argument("--runs-dir", default=None, help="thư mục runs/ (tùy chọn) để vẽ thêm đường cong optimizer")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    df = clean_log(pd.read_csv(a.log_csv))
    plot_model_comparison(df, a.out_dir)
    plot_per_class(df, a.out_dir)
    model = a.ablation_model or pick_ablation_model(df)
    if (df["group"].isin(["leads", "aug"])).any():
        plot_ablation(df, model, a.out_dir)
    if (df["group"] == "opt").any():
        plot_optimizers(a.runs_dir, df, model, a.out_dir)   # không có runs_dir thì chỉ vẽ cột AUC
    print("Đã lưu hình vào", a.out_dir)


if __name__ == "__main__":
    main()
