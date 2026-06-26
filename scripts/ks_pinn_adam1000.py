from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "ks"
FIGURE_DIR = OUT_DIR / "figures"


CONFIG = {
    "device": "cuda",
    "dtype": "float32",
    "seed": 42,
    "data_path": str(ROOT / "data" / "ks" / "ks.mat"),
    "network": {
        "arch": "JAXPI ModifiedMlp",
        "input_dim": 2,
        "output_dim": 1,
        "hidden_width": 256,
        "hidden_depth": 5,
        "activation": "tanh",
        "periodic_embedding_period": math.pi,
        "fourier_dim": 256,
        "fourier_scale": 1.0,
        "weight_factorization": True,
        "weight_fact_mean": 0.5,
        "weight_fact_stddev": 0.1,
        "time_scale": "first_time_window_end",
    },
    "kuramoto_sivashinsky": {
        "coeff_advection": 5.0,
        "coeff_diffusion": 0.5,
        "coeff_fourth": 0.005,
        "num_time_windows": 10,
        "train_first_time_window_only": True,
    },
    "points": {
        "q_pde": 4096,
        "sampling_seed": 42,
        "ic_points": "all_x_star",
    },
    "loss_weights": {
        "ic": 1.0,
        "pde": 1.0,
    },
    "optimizer": {
        "name": "Adam",
        "lr": 1.0e-3,
        "steps": 1000,
        "warmup_steps": 20,
        "repeats": 3,
        "record_every": 1,
    },
    "timing": {
        "cuda_synchronize": True,
        "reset_peak_memory": True,
        "include_warmup_in_timing": False,
    },
}


def dtype_from_config() -> torch.dtype:
    return torch.float64 if CONFIG["dtype"] == "float64" else torch.float32


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sync(device: str | torch.device) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()


def reset_peak_memory(device: str | torch.device) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def peak_memory_mb(device: str | torch.device) -> float | None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        return float(torch.cuda.max_memory_allocated() / 1024**2)
    return None


class DenseWF(nn.Module):
    def __init__(self, in_dim, out_dim, weight_fact=False, mean=0.5, stddev=0.1):
        super().__init__()
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        if weight_fact:
            log_g = mean + stddev * torch.randn(out_dim)
            g = torch.exp(log_g)
            self.v = nn.Parameter(scale * torch.randn(in_dim, out_dim) / g)
            self.log_g = nn.Parameter(log_g)
            self.weight_fact = True
        else:
            self.v = nn.Parameter(scale * torch.randn(in_dim, out_dim))
            self.register_parameter("log_g", None)
            self.weight_fact = False
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def kernel(self):
        if self.weight_fact:
            return self.v * torch.exp(self.log_g).reshape(1, -1)
        return self.v

    def forward(self, X):
        return X @ self.kernel() + self.bias


class FourierEmbs(nn.Module):
    def __init__(self, in_dim, embed_dim, embed_scale):
        super().__init__()
        self.kernel = nn.Parameter(embed_scale * torch.randn(in_dim, embed_dim // 2))

    def forward(self, X):
        Z = X @ self.kernel
        return torch.cat([torch.cos(Z), torch.sin(Z)], dim=-1)


class JaxpiModifiedMlp(nn.Module):
    def __init__(self, hidden_dim, num_layers, fourier_dim, fourier_scale, period, t_scale, weight_fact=True):
        super().__init__()
        net_cfg = CONFIG["network"]
        self.period = float(period)
        self.t_scale = float(t_scale)
        self.fourier = FourierEmbs(3, fourier_dim, fourier_scale)
        self.u_layer = DenseWF(
            fourier_dim,
            hidden_dim,
            weight_fact=weight_fact,
            mean=net_cfg["weight_fact_mean"],
            stddev=net_cfg["weight_fact_stddev"],
        )
        self.v_layer = DenseWF(
            fourier_dim,
            hidden_dim,
            weight_fact=weight_fact,
            mean=net_cfg["weight_fact_mean"],
            stddev=net_cfg["weight_fact_stddev"],
        )
        self.layers = nn.ModuleList(
            [
                DenseWF(
                    fourier_dim if i == 0 else hidden_dim,
                    hidden_dim,
                    weight_fact=weight_fact,
                    mean=net_cfg["weight_fact_mean"],
                    stddev=net_cfg["weight_fact_stddev"],
                )
                for i in range(num_layers)
            ]
        )
        self.out_layer = DenseWF(hidden_dim, 1, weight_fact=weight_fact)

    def embed(self, X):
        t = X[:, 0:1] / self.t_scale
        x = X[:, 1:2]
        Y = torch.cat([t, torch.cos(self.period * x), torch.sin(self.period * x)], dim=1)
        return self.fourier(Y)

    def forward(self, X):
        X = self.embed(X)
        U = torch.tanh(self.u_layer(X))
        V = torch.tanh(self.v_layer(X))
        for layer in self.layers:
            H = torch.tanh(layer(X))
            X = H * U + (1.0 - H) * V
        return self.out_layer(X)


TANH = {
    "f": torch.tanh,
    "d1": lambda z, a: 1.0 - a * a,
    "d2": lambda z, a: -2.0 * a * (1.0 - a * a),
    "d3": lambda z, a: (-2.0 + 6.0 * a * a) * (1.0 - a * a),
    "d4": lambda z, a: (16.0 * a - 24.0 * a * a * a) * (1.0 - a * a),
}
COS = {
    "f": torch.cos,
    "d1": lambda z, a: -torch.sin(z),
    "d2": lambda z, a: -a,
    "d3": lambda z, a: torch.sin(z),
    "d4": lambda z, a: a,
}
SIN = {
    "f": torch.sin,
    "d1": lambda z, a: torch.cos(z),
    "d2": lambda z, a: -a,
    "d3": lambda z, a: -torch.cos(z),
    "d4": lambda z, a: a,
}


def unary_jet4(Z, Zt, Zx, Zxx, Zxxx, Zxxxx, phi):
    A = phi["f"](Z)
    p1 = phi["d1"](Z, A)
    p2 = phi["d2"](Z, A)
    p3 = phi["d3"](Z, A)
    p4 = phi["d4"](Z, A)
    At = p1 * Zt
    Ax = p1 * Zx
    Axx = p2 * Zx * Zx + p1 * Zxx
    Axxx = p3 * Zx.pow(3) + 3.0 * p2 * Zx * Zxx + p1 * Zxxx
    Axxxx = (
        p4 * Zx.pow(4)
        + 6.0 * p3 * Zx * Zx * Zxx
        + 3.0 * p2 * Zxx * Zxx
        + 4.0 * p2 * Zx * Zxxx
        + p1 * Zxxxx
    )
    return A, At, Ax, Axx, Axxx, Axxxx


def linear_jet4(A, At, Ax, Axx, Axxx, Axxxx, dense):
    n = A.shape[0]
    W = dense.kernel()
    packed = torch.cat([A, At, Ax, Axx, Axxx, Axxxx], dim=0) @ W
    Z, Zt, Zx, Zxx, Zxxx, Zxxxx = torch.split(packed, n, dim=0)
    return Z + dense.bias, Zt, Zx, Zxx, Zxxx, Zxxxx


def linear_fourier(W, A, At, Ax, Axx, Axxx, Axxxx):
    n = A.shape[0]
    packed = torch.cat([A, At, Ax, Axx, Axxx, Axxxx], dim=0) @ W
    return torch.split(packed, n, dim=0)


def add_jet4(*args):
    A = args[:6]
    B = args[6:]
    return tuple(a + b for a, b in zip(A, B))


def sub_jet4(*args):
    A = args[:6]
    B = args[6:]
    return tuple(a - b for a, b in zip(A, B))


def mul_jet4(A, At, Ax, Axx, Axxx, Axxxx, B, Bt, Bx, Bxx, Bxxx, Bxxxx):
    C = A * B
    Ct = At * B + A * Bt
    Cx = Ax * B + A * Bx
    Cxx = Axx * B + 2.0 * Ax * Bx + A * Bxx
    Cxxx = Axxx * B + 3.0 * Axx * Bx + 3.0 * Ax * Bxx + A * Bxxx
    Cxxxx = Axxxx * B + 4.0 * Axxx * Bx + 6.0 * Axx * Bxx + 4.0 * Ax * Bxxx + A * Bxxxx
    return C, Ct, Cx, Cxx, Cxxx, Cxxxx


def jaxpi_embedding_jet(model: JaxpiModifiedMlp, X: torch.Tensor):
    t = X[:, 0:1] / model.t_scale
    x = X[:, 1:2]
    p = model.period
    c = torch.cos(p * x)
    s = torch.sin(p * x)
    A = torch.cat([t, c, s], dim=1)
    At = torch.zeros_like(A)
    Ax = torch.zeros_like(A)
    Axx = torch.zeros_like(A)
    Axxx = torch.zeros_like(A)
    Axxxx = torch.zeros_like(A)
    At[:, 0] = 1.0 / model.t_scale
    Ax[:, 1:2] = -p * s
    Axx[:, 1:2] = -(p**2) * c
    Axxx[:, 1:2] = (p**3) * s
    Axxxx[:, 1:2] = (p**4) * c
    Ax[:, 2:3] = p * c
    Axx[:, 2:3] = -(p**2) * s
    Axxx[:, 2:3] = -(p**3) * c
    Axxxx[:, 2:3] = (p**4) * s

    Z = linear_fourier(model.fourier.kernel, A, At, Ax, Axx, Axxx, Axxxx)
    C = unary_jet4(*Z, COS)
    S = unary_jet4(*Z, SIN)
    return tuple(torch.cat([c_item, s_item], dim=1) for c_item, s_item in zip(C, S))


def jaxpi_modified_mlp_jet(model: JaxpiModifiedMlp, X: torch.Tensor):
    X_jet = jaxpi_embedding_jet(model, X)
    U = unary_jet4(*linear_jet4(*X_jet, model.u_layer), TANH)
    V = unary_jet4(*linear_jet4(*X_jet, model.v_layer), TANH)
    state = X_jet
    for layer in model.layers:
        H = unary_jet4(*linear_jet4(*state, layer), TANH)
        state = add_jet4(*V, *mul_jet4(*H, *sub_jet4(*U, *V)))
    return linear_jet4(*state, model.out_layer)


def load_dataset():
    data = scipy.io.loadmat(CONFIG["data_path"])
    u_key = "u" if "u" in data else "usol"
    u_ref = torch.tensor(data[u_key], dtype=torch.float32)
    t_star = torch.tensor(data["t"].reshape(-1), dtype=torch.float32)
    x_star = torch.tensor(data["x"].reshape(-1), dtype=torch.float32)
    return u_ref, t_star, x_star


def make_model_and_data():
    device = CONFIG["device"]
    dtype = torch.float64 if CONFIG["dtype"] == "float64" else torch.float32
    set_seed(int(CONFIG["seed"]))
    u_ref, t_star, x_star = load_dataset()
    u_ref = u_ref.to(device=device, dtype=dtype)
    t_star = t_star.to(device=device, dtype=dtype)
    x_star = x_star.to(device=device, dtype=dtype)

    ks_cfg = CONFIG["kuramoto_sivashinsky"]
    n_time = len(t_star) // int(ks_cfg["num_time_windows"])
    t_window = t_star[:n_time]
    t0 = t_window[0]
    t1 = t_window[-1] * 1.01
    x0 = x_star[0]
    x1 = x_star[-1]
    t_scale = float(t_window[-1].detach().cpu())

    point_cfg = CONFIG["points"]
    gen = torch.Generator(device=device)
    gen.manual_seed(int(point_cfg["sampling_seed"]))
    t_pde = t0 + (t1 - t0) * torch.rand(int(point_cfg["q_pde"]), 1, device=device, dtype=dtype, generator=gen)
    x_pde = x0 + (x1 - x0) * torch.rand(int(point_cfg["q_pde"]), 1, device=device, dtype=dtype, generator=gen)
    X_pde = torch.cat([t_pde, x_pde], dim=1)

    X_ic = torch.cat([torch.full_like(x_star.reshape(-1, 1), t0), x_star.reshape(-1, 1)], dim=1)
    u_ic = u_ref[0, :].reshape(-1, 1)

    net_cfg = CONFIG["network"]
    model = JaxpiModifiedMlp(
        hidden_dim=net_cfg["hidden_width"],
        num_layers=net_cfg["hidden_depth"],
        fourier_dim=net_cfg["fourier_dim"],
        fourier_scale=net_cfg["fourier_scale"],
        period=net_cfg["periodic_embedding_period"],
        t_scale=max(t_scale, 1.0e-12),
        weight_fact=net_cfg["weight_factorization"],
    ).to(device=device, dtype=dtype)

    data = {
        "X_ic": X_ic,
        "u_ic": u_ic,
        "X_pde": X_pde,
        "t0": t0,
        "t1": t1,
        "x0": x0,
        "x1": x1,
        "num_time_points_first_window": n_time,
    }
    layers = f"JAXPI ModifiedMlp width={net_cfg['hidden_width']} depth={net_cfg['hidden_depth']} fourier={net_cfg['fourier_dim']}"
    return model, data, layers


def loss_ad(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    ks = CONFIG["kuramoto_sivashinsky"]
    sizes = [data["X_ic"].shape[0], data["X_pde"].shape[0]]
    X = torch.cat([data["X_ic"], data["X_pde"]], dim=0).detach().clone()
    X.requires_grad_(True)

    U = model(X)
    DU = torch.autograd.grad(U, X, torch.ones_like(U), create_graph=True)[0]
    Ut = DU[:, 0:1]
    Ux = DU[:, 1:2]
    Uxx = torch.autograd.grad(Ux, X, torch.ones_like(Ux), create_graph=True)[0][:, 1:2]
    Uxxx = torch.autograd.grad(Uxx, X, torch.ones_like(Uxx), create_graph=True)[0][:, 1:2]
    Uxxxx = torch.autograd.grad(Uxxx, X, torch.ones_like(Uxxx), create_graph=True)[0][:, 1:2]

    U_ic, U_pde = torch.split(U, sizes)
    _, Ut_pde = torch.split(Ut, sizes)
    _, Ux_pde = torch.split(Ux, sizes)
    _, Uxx_pde = torch.split(Uxx, sizes)
    _, Uxxxx_pde = torch.split(Uxxxx, sizes)

    loss_ic = (U_ic - data["u_ic"]).square().mean()
    residual = (
        Ut_pde
        + ks["coeff_advection"] * U_pde * Ux_pde
        + ks["coeff_diffusion"] * Uxx_pde
        + ks["coeff_fourth"] * Uxxxx_pde
    )
    loss_pde = residual.square().mean()
    loss = weights["ic"] * loss_ic + weights["pde"] * loss_pde
    parts = {"ic": loss_ic.detach(), "pde": loss_pde.detach(), "total": loss.detach()}
    return loss, parts


def loss_ed(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    ks = CONFIG["kuramoto_sivashinsky"]
    sizes = [data["X_ic"].shape[0], data["X_pde"].shape[0]]
    X = torch.cat([data["X_ic"], data["X_pde"]], dim=0)
    U, Ut, Ux, Uxx, _, Uxxxx = jaxpi_modified_mlp_jet(model, X)
    U_ic, U_pde = torch.split(U, sizes)
    _, Ut_pde = torch.split(Ut, sizes)
    _, Ux_pde = torch.split(Ux, sizes)
    _, Uxx_pde = torch.split(Uxx, sizes)
    _, Uxxxx_pde = torch.split(Uxxxx, sizes)

    loss_ic = (U_ic - data["u_ic"]).square().mean()
    residual = (
        Ut_pde
        + ks["coeff_advection"] * U_pde * Ux_pde
        + ks["coeff_diffusion"] * Uxx_pde
        + ks["coeff_fourth"] * Uxxxx_pde
    )
    loss_pde = residual.square().mean()
    loss = weights["ic"] * loss_ic + weights["pde"] * loss_pde
    parts = {"ic": loss_ic.detach(), "pde": loss_pde.detach(), "total": loss.detach()}
    return loss, parts


def flatten_gradients(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])


def validate_initial_consistency(model_ad: nn.Module, model_ed: nn.Module, data: dict[str, torch.Tensor]) -> dict:
    model_ad.zero_grad(set_to_none=True)
    model_ed.zero_grad(set_to_none=True)
    ad_loss, ad_parts = loss_ad(model_ad, data)
    ed_loss, ed_parts = loss_ed(model_ed, data)
    ad_loss.backward()
    ed_loss.backward()
    grad_ad = flatten_gradients(model_ad)
    grad_ed = flatten_gradients(model_ed)
    grad_rel_l2 = torch.linalg.norm(grad_ad - grad_ed) / torch.linalg.norm(grad_ad).clamp_min(1.0e-30)
    grad_cosine = torch.dot(grad_ad, grad_ed) / (torch.linalg.norm(grad_ad) * torch.linalg.norm(grad_ed))
    return {
        "loss_ad": float(ad_loss.detach().cpu()),
        "loss_ed": float(ed_loss.detach().cpu()),
        "loss_abs_diff": float((ad_loss - ed_loss).abs().detach().cpu()),
        "loss_rel_diff": float(((ad_loss - ed_loss).abs() / ad_loss.abs().clamp_min(1.0e-30)).detach().cpu()),
        "grad_max_abs_diff": float((grad_ad - grad_ed).abs().max().detach().cpu()),
        "grad_rel_l2": float(grad_rel_l2.detach().cpu()),
        "grad_cosine": float(grad_cosine.detach().cpu()),
        "parts_ad": {k: float(v.detach().cpu()) for k, v in ad_parts.items()},
        "parts_ed": {k: float(v.detach().cpu()) for k, v in ed_parts.items()},
    }


def run_steps(model: nn.Module, data: dict[str, torch.Tensor], loss_fn, steps: int, lr: float, record_every: int) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    loss = None
    parts = None
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, parts = loss_fn(model, data)
        loss.backward()
        optimizer.step()
        if record_every > 0 and step % record_every == 0:
            row = {"step": step, "loss": float(loss.detach().cpu())}
            row.update({f"loss_{key}": float(value.detach().cpu()) for key, value in parts.items() if key != "total"})
            history.append(row)
    return {
        "final_loss": float(loss.detach().cpu()),
        "final_parts": {key: float(value.detach().cpu()) for key, value in parts.items()},
        "history": history,
    }


def timed_train(model: nn.Module, data: dict[str, torch.Tensor], loss_fn, backend: str) -> dict:
    opt_cfg = CONFIG["optimizer"]
    device = CONFIG["device"]
    sync(device)
    reset_peak_memory(device)
    t0 = time.perf_counter()
    result = run_steps(model, data, loss_fn, int(opt_cfg["steps"]), float(opt_cfg["lr"]), int(opt_cfg["record_every"]))
    sync(device)
    result.update({"backend": backend, "seconds": time.perf_counter() - t0, "peak_memory_mb": peak_memory_mb(device)})
    return result


def warmup(data: dict[str, torch.Tensor], base_model: nn.Module) -> None:
    steps = int(CONFIG["optimizer"]["warmup_steps"])
    if steps <= 0:
        return
    lr = float(CONFIG["optimizer"]["lr"])
    run_steps(copy.deepcopy(base_model), data, loss_ad, steps, lr, record_every=0)
    run_steps(copy.deepcopy(base_model), data, loss_ed, steps, lr, record_every=0)
    sync(CONFIG["device"])


def run_experiment() -> tuple[list[dict], list[dict], dict]:
    model0, data, layers = make_model_and_data()
    warmup(data, model0)
    consistency = validate_initial_consistency(copy.deepcopy(model0), copy.deepcopy(model0), data)
    summary_rows = []
    history_rows = []
    for repeat in range(1, int(CONFIG["optimizer"]["repeats"]) + 1):
        model_ad = copy.deepcopy(model0)
        model_ed = copy.deepcopy(model0)
        ad = timed_train(model_ad, data, loss_ad, "AD")
        ed = timed_train(model_ed, data, loss_ed, "ED")
        summary_rows.append(
            {
                "repeat": repeat,
                "layers": layers,
                "backend_ad": "AD",
                "backend_ed": "ED",
                "ad_seconds": ad["seconds"],
                "ed_seconds": ed["seconds"],
                "speedup": ad["seconds"] / ed["seconds"],
                "ad_peak_memory_mb": ad["peak_memory_mb"],
                "ed_peak_memory_mb": ed["peak_memory_mb"],
                "ad_final_loss": ad["final_loss"],
                "ed_final_loss": ed["final_loss"],
                "ad_final_loss_ic": ad["final_parts"]["ic"],
                "ad_final_loss_pde": ad["final_parts"]["pde"],
                "ed_final_loss_ic": ed["final_parts"]["ic"],
                "ed_final_loss_pde": ed["final_parts"]["pde"],
            }
        )
        if repeat == 1:
            for row in ad["history"]:
                history_rows.append({"backend": "AD", **row})
            for row in ed["history"]:
                history_rows.append({"backend": "ED", **row})
    return summary_rows, history_rows, consistency


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_config_report(path: Path, layers: str | None = None, data: dict[str, torch.Tensor] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = []
    if layers is not None:
        extra.append(f"- layers: `{layers}`")
    if data is not None:
        extra.extend(
            [
                f"- IC points: `{data['X_ic'].shape[0]}`",
                f"- PDE collocation points: `{data['X_pde'].shape[0]}`",
                f"- first window t range: `[{float(data['t0'].detach().cpu())}, {float(data['t1'].detach().cpu())}]`",
                f"- x range: `[{float(data['x0'].detach().cpu())}, {float(data['x1'].detach().cpu())}]`",
                f"- first-window time grid points: `{data['num_time_points_first_window']}`",
            ]
        )
    lines = [
        "# Kuramoto-Sivashinsky PINN AD vs ED 1000-step Adam Configuration",
        "",
        "This script is the standalone official KS PINN training benchmark.",
        "",
        "```text",
        "scripts/ks_pinn_adam1000.py",
        "```",
        "",
        "It compares full PINN training loss for the JAXPI-style KS setup: initial condition plus PDE residual.",
        "",
        "## Loss",
        "",
        "The local JAXPI example uses periodic embedding in `x`, so no explicit periodic boundary loss is added.",
        "",
        "```text",
        "L = MSE[u(t0, x) - u0(x)]",
        "  + MSE[u_t + c1 u u_x + c2 u_xx + c4 u_xxxx]",
        "```",
        "",
        "AD and ED both use the all-points layout:",
        "",
        "- concatenate IC points and PDE collocation points",
        "- evaluate prediction and coordinate derivatives once on the concatenated batch",
        "- split the outputs and assemble IC and PDE losses",
        "",
        "This intentionally computes unused coordinate derivatives on IC points, but keeps GPU work in fewer larger batched operations.",
        "",
        "## Parameters",
        "",
        "```json",
        json.dumps(CONFIG, indent=2),
        "```",
        "",
        "Note: the coefficients match the local JAXPI `models.py` implementation (`5, 0.5, 0.005`).",
        "If the paper should instead follow the documentation formula (`100/16`, `100/16^2`, `100/16^4`), change these coefficients before the formal run.",
        "",
        *extra,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_history(history_rows: list[dict]) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for backend, style in [("AD", "-"), ("ED", "--")]:
        rows = [row for row in history_rows if row["backend"] == backend]
        rows.sort(key=lambda row: int(row["step"]))
        ax.plot([int(row["step"]) for row in rows], [float(row["loss"]) for row in rows], style, label=backend, linewidth=1.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ks_pinn_adam1000_history.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "ks_pinn_adam1000_history.tiff", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    if not any([args.write_config, args.run, args.plot]):
        args.write_config = True

    if args.write_config:
        model, data, layers = make_model_and_data()
        del model
        write_config_report(OUT_DIR / "ks_pinn_adam1000_config.md", layers=layers, data=data)
        print(f"Wrote {OUT_DIR / 'ks_pinn_adam1000_config.md'}")

    history_rows = []
    if args.run:
        summary_rows, history_rows, consistency = run_experiment()
        write_csv(OUT_DIR / "ks_pinn_adam1000_summary.csv", summary_rows)
        write_csv(OUT_DIR / "ks_pinn_adam1000_history.csv", history_rows)
        (OUT_DIR / "ks_pinn_adam1000_consistency.json").write_text(json.dumps(consistency, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_DIR / 'ks_pinn_adam1000_summary.csv'}")
        print(f"Wrote {OUT_DIR / 'ks_pinn_adam1000_history.csv'}")
        print(f"Wrote {OUT_DIR / 'ks_pinn_adam1000_consistency.json'}")
        avg_ad = sum(row["ad_seconds"] for row in summary_rows) / len(summary_rows)
        avg_ed = sum(row["ed_seconds"] for row in summary_rows) / len(summary_rows)
        print(f"AD seconds mean: {avg_ad:.6f}")
        print(f"ED seconds mean: {avg_ed:.6f}")
        print(f"Speedup: {avg_ad / avg_ed:.6f}")

    if args.plot:
        if not history_rows:
            path = OUT_DIR / "ks_pinn_adam1000_history.csv"
            if path.exists():
                with path.open(newline="", encoding="utf-8") as f:
                    history_rows = list(csv.DictReader(f))
        if history_rows:
            plot_history(history_rows)
            print(f"Wrote {FIGURE_DIR / 'ks_pinn_adam1000_history.png'}")


if __name__ == "__main__":
    main()
