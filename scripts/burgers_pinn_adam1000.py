from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "burgers"
FIGURE_DIR = OUT_DIR / "figures"


CONFIG = {
    "device": "cuda",
    "dtype": "float32",
    "seed": 0,
    "case_id": 0,
    "data_path": str(ROOT / "data" / "burgers" / "Burger.mat"),
    "network": {
        "input_dim": 2,
        "output_dim": 1,
        "hidden_width": 64,
        "hidden_depth": 6,
        "activation": "tanh",
        "input_normalization": "mean_std_from_reference_grid",
    },
    "burgers": {
        "viscosity": 0.01,
        "domain_x": [0.0, 1.0],
        "domain_t": [0.0, 1.0],
    },
    "training_points": {
        "p_ic": 101,
        "p_bc": 1000,
        "q_pde": 10000,
        "sampling_seed": 0,
    },
    "loss_weights": {
        "ic": 20.0,
        "bc_value": 1.0,
        "bc_derivative": 1.0,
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


def load_case() -> dict:
    data = scipy.io.loadmat(CONFIG["data_path"])
    output = data["output"].astype(np.float32)
    tspan = data["tspan"].reshape(-1).astype(np.float32)

    case_id = int(CONFIG["case_id"])
    solution = output[case_id]
    u0 = solution[0]
    x = np.linspace(0.0, 1.0, solution.shape[1], dtype=np.float32)
    t = tspan.astype(np.float32)
    xx, tt = np.meshgrid(x, t, indexing="ij")

    return {
        "x": x,
        "t": t,
        "u0": u0.astype(np.float32),
        "solution": solution.astype(np.float32),
        "X_ref": np.hstack([xx.reshape(-1, 1), tt.reshape(-1, 1)]).astype(np.float32),
        "S_ref": solution.T.reshape(-1, 1).astype(np.float32),
    }


def sample_training_points(case: dict) -> dict:
    cfg = CONFIG["training_points"]
    rng = np.random.default_rng(int(cfg["sampling_seed"]))

    p_ic = int(cfg["p_ic"])
    p_bc = int(cfg["p_bc"])
    q_pde = int(cfg["q_pde"])

    x_ic = np.linspace(0.0, 1.0, p_ic, dtype=np.float32)[:, None]
    t_ic = np.zeros((p_ic, 1), dtype=np.float32)
    u_ic = np.interp(x_ic.reshape(-1), case["x"], case["u0"]).reshape(-1, 1).astype(np.float32)

    t_bc = rng.random((p_bc, 1), dtype=np.float32)
    x_pde = rng.random((q_pde, 1), dtype=np.float32)
    t_pde = rng.random((q_pde, 1), dtype=np.float32)

    return {
        "X_ic": np.hstack([x_ic, t_ic]).astype(np.float32),
        "u_ic": u_ic,
        "X_left": np.hstack([np.zeros((p_bc, 1), dtype=np.float32), t_bc]).astype(np.float32),
        "X_right": np.hstack([np.ones((p_bc, 1), dtype=np.float32), t_bc]).astype(np.float32),
        "X_pde": np.hstack([x_pde, t_pde]).astype(np.float32),
    }


def tensorize(points: dict, device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {key: torch.tensor(value, device=device, dtype=dtype) for key, value in points.items()}


def make_model_and_data():
    device = CONFIG["device"]
    dtype = dtype_from_config()
    set_seed(int(CONFIG["seed"]))

    case = load_case()
    X_ref = torch.tensor(case["X_ref"], device=device, dtype=dtype)
    net_cfg = CONFIG["network"]
    layers = [net_cfg["input_dim"]] + [net_cfg["hidden_width"]] * net_cfg["hidden_depth"] + [net_cfg["output_dim"]]
    model = NormalizedMlp(layers, X_ref).to(device=device, dtype=dtype)
    data = tensorize(sample_training_points(case), device, dtype)
    return model, data, layers


def grad(Y: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(Y, X, torch.ones_like(Y), create_graph=True)[0]


def loss_ad(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    nu = float(CONFIG["burgers"]["viscosity"])

    sizes = [
        data["X_ic"].shape[0],
        data["X_left"].shape[0],
        data["X_right"].shape[0],
        data["X_pde"].shape[0],
    ]
    X = torch.cat([data["X_ic"], data["X_left"], data["X_right"], data["X_pde"]], dim=0).detach().clone()
    X.requires_grad_(True)

    U = model(X)
    DU = grad(U, X)
    DU_x = grad(DU[:, 0:1], X)
    U_ic, U_left, U_right, U_pde = torch.split(U, sizes)
    DU_ic, DU_left, DU_right, DU_pde = torch.split(DU, sizes)
    _, _, _, DU_x_pde = torch.split(DU_x, sizes)

    loss_ic = (U_ic - data["u_ic"]).square().mean()
    loss_bc_value = (U_right - U_left).square().mean()
    loss_bc_derivative = (DU_right[:, 0:1] - DU_left[:, 0:1]).square().mean()
    residual = DU_pde[:, 1:2] + U_pde * DU_pde[:, 0:1] - nu * DU_x_pde[:, 0:1]
    loss_pde = residual.square().mean()

    loss = (
        weights["ic"] * loss_ic
        + weights["bc_value"] * loss_bc_value
        + weights["bc_derivative"] * loss_bc_derivative
        + weights["pde"] * loss_pde
    )
    parts = {
        "ic": loss_ic.detach(),
        "bc_value": loss_bc_value.detach(),
        "bc_derivative": loss_bc_derivative.detach(),
        "pde": loss_pde.detach(),
        "total": loss.detach(),
    }
    return loss, parts


def ed_u_ux_ut_uxx(model: NormalizedMlp, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    A = (X - model.X_mean) / model.X_std
    Ax = torch.zeros_like(A)
    At = torch.zeros_like(A)
    Axx = torch.zeros_like(A)
    scale = 1.0 / model.X_std.reshape(-1)
    Ax[:, 0] = scale[0]
    At[:, 1] = scale[1]

    for layer_id, layer in enumerate(model.layers):
        n = A.shape[0]
        packed = torch.cat([A, Ax, At, Axx], dim=0) @ layer.weight.T
        Z, Zx, Zt, Zxx = torch.split(packed, n, dim=0)
        Z = Z + layer.bias
        if layer_id < len(model.layers) - 1:
            A = torch.tanh(Z)
            phi1 = 1.0 - A * A
            phi2 = -2.0 * A * phi1
            Ax = phi1 * Zx
            At = phi1 * Zt
            Axx = phi2 * Zx * Zx + phi1 * Zxx
        else:
            A = Z
            Ax = Zx
            At = Zt
            Axx = Zxx
    return A, Ax, At, Axx


def loss_ed(model: nn.Module, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = CONFIG["loss_weights"]
    nu = float(CONFIG["burgers"]["viscosity"])

    sizes = [
        data["X_ic"].shape[0],
        data["X_left"].shape[0],
        data["X_right"].shape[0],
        data["X_pde"].shape[0],
    ]
    X = torch.cat([data["X_ic"], data["X_left"], data["X_right"], data["X_pde"]], dim=0)
    U, Ux, Ut, Uxx = ed_u_ux_ut_uxx(model, X)
    U_ic, U_left, U_right, U_pde = torch.split(U, sizes)
    Ux_ic, Ux_left, Ux_right, Ux_pde = torch.split(Ux, sizes)
    _, _, _, Ut_pde = torch.split(Ut, sizes)
    _, _, _, Uxx_pde = torch.split(Uxx, sizes)

    loss_ic = (U_ic - data["u_ic"]).square().mean()
    loss_bc_value = (U_right - U_left).square().mean()
    loss_bc_derivative = (Ux_right[:, 0:1] - Ux_left[:, 0:1]).square().mean()
    residual = Ut_pde[:, 0:1] + U_pde * Ux_pde[:, 0:1] - nu * Uxx_pde[:, 0:1]
    loss_pde = residual.square().mean()

    loss = (
        weights["ic"] * loss_ic
        + weights["bc_value"] * loss_bc_value
        + weights["bc_derivative"] * loss_bc_derivative
        + weights["pde"] * loss_pde
    )
    parts = {
        "ic": loss_ic.detach(),
        "bc_value": loss_bc_value.detach(),
        "bc_derivative": loss_bc_derivative.detach(),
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
                "ad_final_loss_ic": ad["final_parts"]["ic"],
                "ad_final_loss_bc_value": ad["final_parts"]["bc_value"],
                "ad_final_loss_bc_derivative": ad["final_parts"]["bc_derivative"],
                "ad_final_loss_pde": ad["final_parts"]["pde"],
                "ed_final_loss_ic": ed["final_parts"]["ic"],
                "ed_final_loss_bc_value": ed["final_parts"]["bc_value"],
                "ed_final_loss_bc_derivative": ed["final_parts"]["bc_derivative"],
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


def write_config_report(path: Path, layers: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Burgers PINN AD vs ED 1000-step Adam Configuration",
        "",
        "This script is the standalone official Burgers PINN training benchmark.",
        "",
        "```text",
        "scripts/burgers_pinn_adam1000.py",
        "```",
        "",
        "It compares full PINN training loss, not only PDE residual evaluation.",
        "",
        "## Loss",
        "",
        "```text",
        "L = 20 MSE[u(x,0)-u0(x)]",
        "  +  1 MSE[u(1,t)-u(0,t)]",
        "  +  1 MSE[u_x(1,t)-u_x(0,t)]",
        "  +  1 MSE[u_t + u u_x - 0.01 u_xx]",
        "```",
        "",
        "AD and ED both use the all-points layout:",
        "",
        "- concatenate IC, left boundary, right boundary, and PDE collocation points",
        "- evaluate prediction and coordinate derivatives once on the concatenated batch",
        "- split the batch outputs and assemble IC, periodic BC, derivative BC, and PDE losses",
        "",
        "This intentionally computes some unused coordinate derivatives on IC/BC points, but is faster on GPU because it uses fewer and larger batched operations.",
        "",
        "## Parameters",
        "",
        "```json",
        json.dumps(CONFIG, indent=2),
        "```",
    ]
    if layers is not None:
        lines.extend(["", f"- layers: `{layers}`"])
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
    fig.savefig(FIGURE_DIR / "burgers_pinn_adam1000_history.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "burgers_pinn_adam1000_history.tiff", dpi=300, bbox_inches="tight")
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
        model, _, layers = make_model_and_data()
        del model
        write_config_report(OUT_DIR / "burgers_pinn_adam1000_config.md", layers=layers)
        print(f"Wrote {OUT_DIR / 'burgers_pinn_adam1000_config.md'}")

    history_rows = []
    if args.run:
        summary_rows, history_rows, consistency = run_experiment()
        write_csv(OUT_DIR / "burgers_pinn_adam1000_summary.csv", summary_rows)
        write_csv(OUT_DIR / "burgers_pinn_adam1000_history.csv", history_rows)
        (OUT_DIR / "burgers_pinn_adam1000_consistency.json").write_text(
            json.dumps(consistency, indent=2), encoding="utf-8"
        )
        print(f"Wrote {OUT_DIR / 'burgers_pinn_adam1000_summary.csv'}")
        print(f"Wrote {OUT_DIR / 'burgers_pinn_adam1000_history.csv'}")
        print(f"Wrote {OUT_DIR / 'burgers_pinn_adam1000_consistency.json'}")
        avg_ad = sum(row["ad_seconds"] for row in summary_rows) / len(summary_rows)
        avg_ed = sum(row["ed_seconds"] for row in summary_rows) / len(summary_rows)
        print(f"AD seconds mean: {avg_ad:.6f}")
        print(f"ED seconds mean: {avg_ed:.6f}")
        print(f"Speedup: {avg_ad / avg_ed:.6f}")

    if args.plot:
        if not history_rows:
            path = OUT_DIR / "burgers_pinn_adam1000_history.csv"
            if path.exists():
                with path.open(newline="", encoding="utf-8") as f:
                    history_rows = list(csv.DictReader(f))
        if history_rows:
            plot_history(history_rows)
            print(f"Wrote {FIGURE_DIR / 'burgers_pinn_adam1000_history.png'}")


if __name__ == "__main__":
    main()
