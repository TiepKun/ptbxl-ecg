"""Test nhanh cho ptbxl_ecg.viz: mọi hàm vẽ chạy được trên dữ liệu giả và lưu đúng file PNG.

Chạy: python -m pytest -q tests/test_viz.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ptbxl_ecg import viz  # noqa: E402
from ptbxl_ecg.data import SUPERCLASSES  # noqa: E402

MODELS = ["cnn_simple", "resnet1d", "gru"]


@pytest.fixture()
def fake_runs(tmp_path):
    """Log CSV + thư mục runs/ giả có history.csv, preds_test.npy, test_metrics.json."""
    rng = np.random.default_rng(0)
    rows, n_test = [], 60
    y = (rng.random((n_test, 5)) < 0.3).astype(int)

    def add(group, model, leads, aug, seed):
        name = f"{group}_{model}_{leads}_aug{aug}_s{seed}"
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        ep = np.arange(1, 9)
        pd.DataFrame({"epoch": ep, "train_loss": 0.5 / ep, "val_loss": 0.4 / ep + 0.1,
                      "val_auc": 0.8 + 0.01 * ep, "lr": 1e-3 * np.sin(ep / 9 * np.pi),
                      "elapsed_s": ep * 2.0}).to_csv(d / "history.csv", index=False)
        p = np.clip(y * 0.6 + rng.random(y.shape) * 0.5, 0, 1)
        np.save(d / "preds_test.npy", p)
        (d / "test_metrics.json").write_text(json.dumps({"thresholds": [0.5] * 5}))
        rows.append({"run_name": name, "group": group, "model": model, "leads": leads, "aug": aug, "seed": seed,
                     "params": 1000 if group != "baseline" else 0, "best_epoch": 6, "train_time_s": 10.0,
                     "device": "cpu" if group == "baseline" else "cuda", "val_auc": 0.9, "test_auc": 0.9 + 0.001 * seed,
                     **{f"auc_{c}": 0.9 for c in SUPERCLASSES}, **{f"f1_{c}": 0.7 for c in SUPERCLASSES}})

    for s in range(3):
        add("baseline", "baseline_lr", "12", 0, s)
        for m in MODELS:
            add("main", m, "12", 1, s)
        add("leads", "gru", "limb6", 1, s)
        add("leads", "gru", "II", 1, s)
        add("aug", "gru", "12", 0, s)
    df = viz.clean_log(pd.DataFrame(rows))
    return df, tmp_path / "runs", y


def test_log_only_plots(fake_runs, tmp_path):
    df, _, _ = fake_runs
    out = tmp_path / "fig"
    assert viz.pick_ablation_model(df) in ("resnet1d", "gru")  # cnn_simple bị loại
    viz.plot_model_comparison(df, out)
    viz.plot_per_class(df, out)
    viz.plot_ablation(df, "gru", out)
    assert {"model_comparison.png", "per_class_heatmap.png", "ablation.png"} <= {p.name for p in out.iterdir()}


def test_run_based_plots(fake_runs, tmp_path):
    df, runs, y = fake_runs
    out = tmp_path / "fig"
    viz.plot_training_curves(runs, df, out_dir=out)
    viz.plot_aug_curves(runs, df, "gru", out_dir=out)
    preds = {m: viz.load_preds(runs, f"main_{m}_12_aug1_s0")[0] for m in MODELS}
    viz.plot_roc_pr(y, preds, out)
    p, thr = viz.load_preds(runs, "main_gru_12_aug1_s0")
    viz.plot_confusion(y, p, thr, out_dir=out)
    X = np.random.default_rng(1).standard_normal((len(y), 12, 1000)).astype(np.float32)
    viz.plot_prediction_examples(X, y, p, thr, out_dir=out)
    viz.plot_label_stats(y, out)
    bench = pd.DataFrame([{"model": m, "amp": a, "ms_per_step": 10.0 - 4 * a, "peak_mem_mb": 800.0 - 300 * a}
                          for m in MODELS for a in (False, True)])
    viz.plot_amp(bench, out)
    assert {p.name for p in out.glob("*.png")} == {
        "training_curves.png", "aug_curves.png", "roc_pr_curves.png", "confusion_matrices.png",
        "prediction_examples.png", "data_label_stats.png", "amp_benchmark.png"}


def test_training_curves_missing_history(fake_runs, tmp_path):
    df, _, _ = fake_runs
    with pytest.raises(FileNotFoundError):
        viz.plot_training_curves(tmp_path / "khong_co", df)
