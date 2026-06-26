from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "ns"
FIGURE_DIR = OUT_DIR / "figures"


CONFIG = {
    "device": "cuda",
    "dtype": "float32",
    "seed": 0,
    "network": {
        "input_dim": 2,
        "output_dim": 3,
        "hidden_width": 64,
        "hidden_depth": 6,
        "activation": "tanh",
        "input_normalization": "mean_std_from_501x501_reference_grid",
    },
    "navier_stokes": {
        "reynolds": 100.0,
        "domain_x": [0.0, 1.0],
        "domain_y": [0.0, 1.0],
    },
    "points": {
        "norm_grid": 501,
        "q_pde": 10000,
        "sampling_seed": 0,
        "boundary_from_grid": True,
    },
    "loss_weights": {
        "boundary": 1.0,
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


class NormalizedMlp(nn.Module):
    def __init__(self, layers: list[int], X_ref: torch.Tensor):
        super().__init__()
        self.register_buffer("X_mean", X_ref.mean(0, keepdim=True))
        self.register_buffer("X_std", X_ref.std(0, keepdim=True).clamp_min(1.0e-6))
        self.layers = nn.ModuleList([nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)])

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        A = (X - self.X_mean) / self.X_std
        for i, layer in enumerate(self.layers):
            A = layer(A)
            if i < len(self.layers) - 1:
                A = torch.tanh(A)
        return A


def make_reference_and_boundary_points(device: str, dtype: torch.dtype):
    n = int(CONFIG["points"]["norm_grid"])
    x = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    xx = xx.T
    yy = yy.T

    X_wall = torch.cat(
        [
            torch.cat([xx[1:-1, [0]], xx[1:-1, [-1]], xx[[0]].T]),
            torch.cat([yy[1:-1, [0]], yy[1:-1, [-1]], yy[[0]].T]),
        ],
        dim=1,
    )
    X_lid = torch.cat([xx[[-1], 1:-1].T, yy[[-1], 1:-1].T], dim=1)
    X_ref = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1)], dim=1)
    return X_ref, X_wall, X_lid


def make_model_and_data():
    device = CONFIG["device"]
    dtype = dtype_from_config()
    set_seed(int(CONFIG["seed"]))

    X_ref, X_wall, X_lid = make_reference_and_boundary_points(device, dtype)
    net_cfg = CONFIG["network"]
    layers = [net_cfg["input_dim"]] + [net_cfg["hidden_width"]] * net_cfg["hidden_depth"] + [net_cfg["output_dim"]]
    model = NormalizedMlp(layers, X_ref).to(device=device, dtype=dtype)

    torch.manual_seed(int(CONFIG["points"]["sampling_seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(CONFIG["points"]["sampling_seed"]))
    X_pde = torch.rand(int(CONFIG["points"]["q_pde"]), 2, device=device, dtype=dtype)

    data = {
        "X_wall": X_wall,
        "X_lid": X_lid,
        "X_pde": X_pde,
    }
    return model, data, layers


def grad(Y: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(Y, X, torch.ones_like(Y), create_graph=True)[0]


def fwd_gradients(Y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(Y, x, torch.ones_like(Y), create_graph=True)[0]


def loss_ad(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    re = float(CONFIG["navier_stokes"]["reynolds"])
    sizes = [
        data["X_wall"].shape[0],
        data["X_lid"].shape[0],
        data["X_pde"].shape[0],
    ]
    X = torch.cat([data["X_wall"], data["X_lid"], data["X_pde"]], dim=0).detach().clone()
    X.requires_grad_(True)

    U = model(X)
    U_wall, U_lid, U_pde = torch.split(U, sizes)

    u_wall = U_wall[:, 0:1]
    v_wall = U_wall[:, 1:2]
    u_lid = U_lid[:, 0:1]
    v_lid = U_lid[:, 1:2]
    loss_wall = (u_wall.square() + v_wall.square()).mean()
    loss_lid = ((u_lid - 1.0).square() + v_lid.square()).mean()
    loss_boundary = loss_wall + loss_lid

    dummy = torch.ones_like(U, requires_grad=True)
    gradsum = torch.autograd.grad(U, X, dummy, create_graph=True)[0]
    U_x = fwd_gradients(gradsum[:, 0:1], dummy)
    U_y = fwd_gradients(gradsum[:, 1:2], dummy)
    _, _, U_pde_x = torch.split(U_x, sizes)
    _, _, U_pde_y = torch.split(U_y, sizes)

    u = U_pde[:, 0:1]
    v = U_pde[:, 1:2]
    p = U_pde[:, 2:3]
    u_x = U_pde_x[:, 0:1]
    u_y = U_pde_y[:, 0:1]
    v_x = U_pde_x[:, 1:2]
    v_y = U_pde_y[:, 1:2]
    p_x = U_pde_x[:, 2:3]
    p_y = U_pde_y[:, 2:3]

    DU = torch.cat([U_x[:, 0:1], U_y[:, 0:1], U_x[:, 1:2], U_y[:, 1:2]], dim=1)
    dummy2 = torch.ones_like(DU, requires_grad=True)
    gradsum2 = torch.autograd.grad(DU, X, dummy2, create_graph=True)[0]
    DU_x = fwd_gradients(gradsum2[:, 0:1], dummy2)
    DU_y = fwd_gradients(gradsum2[:, 1:2], dummy2)
    _, _, DU_pde_x = torch.split(DU_x, sizes)
    _, _, DU_pde_y = torch.split(DU_y, sizes)
    u_xx = DU_pde_x[:, 0:1]
    v_xx = DU_pde_x[:, 2:3]
    u_yy = DU_pde_y[:, 1:2]
    v_yy = DU_pde_y[:, 3:4]

    res_rho = u_x + v_y
    res_u = u * u_x + v * u_y + p_x - (u_xx + u_yy) / re
    res_v = u * v_x + v * v_y + p_y - (v_xx + v_yy) / re
    loss_pde = torch.cat([res_u, res_v, res_rho], dim=0).square().mean()

    loss = weights["boundary"] * loss_boundary + weights["pde"] * loss_pde
    parts = {
        "boundary": loss_boundary.detach(),
        "wall": loss_wall.detach(),
        "lid": loss_lid.detach(),
        "pde": loss_pde.detach(),
        "total": loss.detach(),
    }
    return loss, parts


def ed_u_jet(model: NormalizedMlp, X: torch.Tensor):
    A = (X - model.X_mean) / model.X_std
    Ax = torch.zeros_like(A)
    Ay = torch.zeros_like(A)
    Axx = torch.zeros_like(A)
    Ayy = torch.zeros_like(A)
    scale = 1.0 / model.X_std.reshape(-1)
    Ax[:, 0] = scale[0]
    Ay[:, 1] = scale[1]

    for layer_id, layer in enumerate(model.layers):
        n = A.shape[0]
        packed = torch.cat([A, Ax, Ay, Axx, Ayy], dim=0) @ layer.weight.T
        Z, Zx, Zy, Zxx, Zyy = torch.split(packed, n, dim=0)
        Z = Z + layer.bias
        if layer_id < len(model.layers) - 1:
            A = torch.tanh(Z)
            phi1 = 1.0 - A * A
            phi2 = -2.0 * A * phi1
            Ax = phi1 * Zx
            Ay = phi1 * Zy
            Axx = phi2 * Zx * Zx + phi1 * Zxx
            Ayy = phi2 * Zy * Zy + phi1 * Zyy
        else:
            A = Z
            Ax = Zx
            Ay = Zy
            Axx = Zxx
            Ayy = Zyy
    return A, Ax, Ay, Axx, Ayy


def loss_ed(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    re = float(CONFIG["navier_stokes"]["reynolds"])
    sizes = [
        data["X_wall"].shape[0],
        data["X_lid"].shape[0],
        data["X_pde"].shape[0],
    ]
    X = torch.cat([data["X_wall"], data["X_lid"], data["X_pde"]], dim=0)
    U, Ux, Uy, Uxx, Uyy = ed_u_jet(model, X)
    U_wall, U_lid, U_pde = torch.split(U, sizes)
    _, _, Ux_pde = torch.split(Ux, sizes)
    _, _, Uy_pde = torch.split(Uy, sizes)
    _, _, Uxx_pde = torch.split(Uxx, sizes)
    _, _, Uyy_pde = torch.split(Uyy, sizes)

    u_wall = U_wall[:, 0:1]
    v_wall = U_wall[:, 1:2]
    u_lid = U_lid[:, 0:1]
    v_lid = U_lid[:, 1:2]
    loss_wall = (u_wall.square() + v_wall.square()).mean()
    loss_lid = ((u_lid - 1.0).square() + v_lid.square()).mean()
    loss_boundary = loss_wall + loss_lid

    u = U_pde[:, 0:1]
    v = U_pde[:, 1:2]
    u_x = Ux_pde[:, 0:1]
    u_y = Uy_pde[:, 0:1]
    v_x = Ux_pde[:, 1:2]
    v_y = Uy_pde[:, 1:2]
    p_x = Ux_pde[:, 2:3]
    p_y = Uy_pde[:, 2:3]
    u_xx = Uxx_pde[:, 0:1]
    v_xx = Uxx_pde[:, 1:2]
    u_yy = Uyy_pde[:, 0:1]
    v_yy = Uyy_pde[:, 1:2]

    res_rho = u_x + v_y
    res_u = u * u_x + v * u_y + p_x - (u_xx + u_yy) / re
    res_v = u * v_x + v * v_y + p_y - (v_xx + v_yy) / re
    loss_pde = torch.cat([res_u, res_v, res_rho], dim=0).square().mean()

    loss = weights["boundary"] * loss_boundary + weights["pde"] * loss_pde
    parts = {
        "boundary": loss_boundary.detach(),
        "wall": loss_wall.detach(),
        "lid": loss_lid.detach(),
        "pde": loss_pde.detach(),
        "total": loss.detach(),
    }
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
    result = run_steps(
        model=model,
        data=data,
        loss_fn=loss_fn,
        steps=int(opt_cfg["steps"]),
        lr=float(opt_cfg["lr"]),
        record_every=int(opt_cfg["record_every"]),
    )
    sync(device)
    result.update(
        {
            "backend": backend,
            "seconds": time.perf_counter() - t0,
            "peak_memory_mb": peak_memory_mb(device),
        }
    )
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
                "layers": str(layers),
                "backend_ad": "AD",
                "backend_ed": "ED",
                "ad_seconds": ad["seconds"],
                "ed_seconds": ed["seconds"],
                "speedup": ad["seconds"] / ed["seconds"],
                "ad_peak_memory_mb": ad["peak_memory_mb"],
                "ed_peak_memory_mb": ed["peak_memory_mb"],
                "ad_final_loss": ad["final_loss"],
                "ed_final_loss": ed["final_loss"],
                "ad_final_loss_boundary": ad["final_parts"]["boundary"],
                "ad_final_loss_wall": ad["final_parts"]["wall"],
                "ad_final_loss_lid": ad["final_parts"]["lid"],
                "ad_final_loss_pde": ad["final_parts"]["pde"],
                "ed_final_loss_boundary": ed["final_parts"]["boundary"],
                "ed_final_loss_wall": ed["final_parts"]["wall"],
                "ed_final_loss_lid": ed["final_parts"]["lid"],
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


def write_config_report(path: Path, layers: list[int] | None = None, data: dict[str, torch.Tensor] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = []
    if layers is not None:
        extra.append(f"- layers: `{layers}`")
    if data is not None:
        extra.extend(
            [
                f"- wall boundary points: `{data['X_wall'].shape[0]}`",
                f"- lid boundary points: `{data['X_lid'].shape[0]}`",
                f"- PDE collocation points: `{data['X_pde'].shape[0]}`",
            ]
        )
    lines = [
        "# Lid-Driven Navier-Stokes PINN AD vs ED 1000-step Adam Configuration",
        "",
        "This script is the standalone official lid-driven NS PINN training benchmark.",
        "",
        "```text",
        "scripts/ns_pinn_adam1000.py",
        "```",
        "",
        "It compares full PINN training loss, not only PDE residual evaluation.",
        "",
        "## Loss",
        "",
        "Boundary loss follows `Lid-driven/INS_PINNs.py`: top lid has `(u, v) = (1, 0)` and the other walls have `(u, v) = (0, 0)`.",
        "",
        "```text",
        "L = MSE_lid[(u-1)^2 + v^2]",
        "  + MSE_wall[u^2 + v^2]",
        "  + MSE_PDE[r_u^2 + r_v^2 + r_c^2]",
        "",
        "r_c = u_x + v_y",
        "r_u = u u_x + v u_y + p_x - (u_xx + u_yy) / Re",
        "r_v = u v_x + v v_y + p_y - (v_xx + v_yy) / Re",
        "```",
        "",
        "AD and ED both use the all-points layout:",
        "",
        "- concatenate wall, lid, and PDE collocation points",
        "- evaluate prediction and coordinate derivatives once on the concatenated batch",
        "- split the outputs and assemble boundary and PDE losses",
        "",
        "This intentionally computes unused coordinate derivatives on boundary points, but keeps the GPU work in fewer larger batched operations.",
        "",
        "## Parameters",
        "",
        "```json",
        json.dumps(CONFIG, indent=2),
        "```",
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
    fig.savefig(FIGURE_DIR / "ns_pinn_adam1000_history.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "ns_pinn_adam1000_history.tiff", dpi=300, bbox_inches="tight")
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
        write_config_report(OUT_DIR / "ns_pinn_adam1000_config.md", layers=layers, data=data)
        print(f"Wrote {OUT_DIR / 'ns_pinn_adam1000_config.md'}")

    history_rows = []
    if args.run:
        summary_rows, history_rows, consistency = run_experiment()
        write_csv(OUT_DIR / "ns_pinn_adam1000_summary.csv", summary_rows)
        write_csv(OUT_DIR / "ns_pinn_adam1000_history.csv", history_rows)
        (OUT_DIR / "ns_pinn_adam1000_consistency.json").write_text(json.dumps(consistency, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_DIR / 'ns_pinn_adam1000_summary.csv'}")
        print(f"Wrote {OUT_DIR / 'ns_pinn_adam1000_history.csv'}")
        print(f"Wrote {OUT_DIR / 'ns_pinn_adam1000_consistency.json'}")
        avg_ad = sum(row["ad_seconds"] for row in summary_rows) / len(summary_rows)
        avg_ed = sum(row["ed_seconds"] for row in summary_rows) / len(summary_rows)
        print(f"AD seconds mean: {avg_ad:.6f}")
        print(f"ED seconds mean: {avg_ed:.6f}")
        print(f"Speedup: {avg_ad / avg_ed:.6f}")

    if args.plot:
        if not history_rows:
            path = OUT_DIR / "ns_pinn_adam1000_history.csv"
            if path.exists():
                with path.open(newline="", encoding="utf-8") as f:
                    history_rows = list(csv.DictReader(f))
        if history_rows:
            plot_history(history_rows)
            print(f"Wrote {FIGURE_DIR / 'ns_pinn_adam1000_history.png'}")


if __name__ == "__main__":
    main()
