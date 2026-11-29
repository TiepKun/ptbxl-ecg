"""Test cho phần bổ sung: chọn optimizer, log theo bước (steps.csv), nhóm ablation `opt`.

Chạy: python -m pytest -q tests/test_optim_logging.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ptbxl_ecg import aggregate, viz  # noqa: E402
from ptbxl_ecg.ablation import build_jobs, job_name  # noqa: E402
from ptbxl_ecg.train import OPT_DEFAULTS, get_args, make_optimizer, run, train_one_epoch  # noqa: E402


@pytest.mark.parametrize("name", list(OPT_DEFAULTS))
def test_make_optimizer(name):
    lr, wd = OPT_DEFAULTS[name]
    opt = make_optimizer(name, nn.Linear(3, 2).parameters(), lr, wd)
    assert opt.param_groups[0]["lr"] == lr and opt.param_groups[0]["weight_decay"] == wd
    assert type(opt).__name__.lower() == name


def test_step_log_records_every_step():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(2 * 10, 5))
    X, Y = torch.randn(64, 2, 10), (torch.rand(64, 5) < 0.3).float()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    log = []
    loss = train_one_epoch(model, X, Y, opt, sched, scaler, nn.BCEWithLogitsLoss(), bs=16, steps=4,
                           device=torch.device("cpu"), use_amp=False, aug=False, step_log=log)
    assert len(log) == 4 and np.isclose(np.mean([r["loss"] for r in log]), loss)
    assert set(log[0]) == {"loss", "grad_norm", "clipped", "amp_scale", "skipped", "lr"}
    assert all(r["amp_scale"] == 1.0 and r["skipped"] == 0 for r in log)   # tắt AMP: scale = 1
    assert all(r["clipped"] == int(r["grad_norm"] > 1.0) for r in log)
    assert log[0]["lr"] < log[1]["lr"]                                     # OneCycle đang tăng lr


def test_opt_jobs_and_names():
    jobs = build_jobs("opt", "gru", [0, 1])
    assert len(jobs) == 2 * 2 and {j["optimizer"] for j in jobs} == {"adam", "sgd"}
    assert job_name(jobs[0]) == "opt_gru_12_aug1_s0_adam"
    assert all("optimizer" not in j for j in build_jobs("all", "gru", [0]))   # nhóm cũ giữ nguyên tên
    assert "main_gru_12_aug1_s0" in [job_name(j) for j in build_jobs("main", "gru", [0])]


def test_summarize_runs_keeps_optimizers_apart():
    base = {"group": "main", "model": "gru", "leads": "12", "aug": 1, "seed": 0, "params": 10, "val_auc": 0.9,
            "test_auc": 0.9, "test_f1_macro": 0.7, **{f"auc_{c}": 0.9 for c in viz.SUPERCLASSES}}
    df = pd.DataFrame([{**base, "config": json.dumps({"lr": 1e-3})},                       # log cũ, không có opt
                       {**base, "group": "opt", "test_auc": 0.8, "config": json.dumps({"opt": "sgd"})}])
    out = aggregate.summarize_runs(df).set_index("model")
    assert out.loc["gru", "test_auc_mean"] == 0.9 and out.loc["gru_sgd", "test_auc_mean"] == 0.8


def test_run_writes_steps_csv_and_optimizer(synth_dir, tmp_path):
    args = get_args(["--data-dir", str(synth_dir), "--model", "cnn_simple", "--epochs", "2", "--batch-size", "32",
                     "--optimizer", "sgd", "--group", "opt", "--out-dir", str(tmp_path / "runs"),
                     "--log-csv", str(tmp_path / "log.csv"), "--device", "cpu"])
    row = run(args)
    d = tmp_path / "runs" / "opt_cnn_simple_12_aug1_s0_sgd"
    steps, hist = pd.read_csv(d / "steps.csv"), pd.read_csv(d / "history.csv")
    assert steps["step"].tolist() == list(range(len(steps))) and steps["epoch"].tolist().count(1) == len(steps) // 2
    assert {"grad_norm_median", "clip_frac", "amp_skipped", "amp_scale"} <= set(hist.columns)
    assert json.loads(row["config"])["opt"] == "sgd" and json.loads(row["config"])["lr"] == OPT_DEFAULTS["sgd"][0]
    df = viz.clean_log(pd.read_csv(tmp_path / "log.csv"))
    assert df["optimizer"].tolist() == ["sgd"]
    viz.plot_step_stats(tmp_path / "runs", {"SGD": d.name}, out_dir=tmp_path / "fig")
    assert (tmp_path / "fig" / "step_stats.png").exists()


def test_plot_optimizers(tmp_path):
    rows = []
    for g, o in [("main", "adamw"), ("opt", "adam"), ("opt", "sgd")]:
        for s in range(2):
            rows.append({"run_name": f"{g}_{o}_{s}", "group": g, "model": "gru", "leads": "12", "aug": 1, "seed": s,
                         "test_auc": 0.9 + 0.01 * s, "config": json.dumps({"opt": o})})
    df = viz.clean_log(pd.DataFrame(rows))
    viz.plot_optimizers(None, df, "gru", out_dir=tmp_path)       # không có runs: chỉ vẽ cột AUC
    assert (tmp_path / "optimizers.png").exists()
    with pytest.raises(ValueError):
        viz.plot_optimizers(None, df[df["group"] == "main"], "gru")
