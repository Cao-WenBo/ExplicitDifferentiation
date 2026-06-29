# Verified residual-specific explicit derivative kernels for physics-informed learning and discretized PDE adjoints

## Abstract

Derivative computation is a central component of scientific computing, ranging from space-time derivatives in physics-informed neural networks (PINNs) to residual Jacobian actions and discrete-adjoint operators in computational fluid dynamics (CFD) solvers. General-purpose automatic differentiation (AD) greatly reduces implementation effort, but it can incur substantial runtime and memory overhead for high-order residuals and complex discretized operators. Explicit derivative kernels can directly exploit problem-specific structure, making derivative evaluations efficient, controllable, and structure-preserving, but they have long been limited by derivation, implementation, and maintenance costs. This work revisits explicit differentiation (ED) as a residual-specific and verifiable derivative-evaluation route enabled by agent-assisted implementation and stringent numerical verification. For PINNs, we propose a residual-specific partial-jet derivative propagation strategy that makes the derivative-state closure of the target PDE residual explicit and realizes it through specialized layerwise kernels, rather than relying solely on nested AD or a generic Taylor-mode transform. Relative to nested AD, the resulting ED kernels achieve floating-point-level agreement in residual and parameter-gradient evaluations, and provide problem-dependent acceleration of complete PINN training, often reaching 2-4× speedups while also reducing peak GPU memory in most cases. As a second realization for discretized PDE adjoints, we apply the same verification-driven explicit-kernel philosophy to a finite-volume CFD residual, where generated tangent-action and transpose-action kernels pass Taylor-remainder, inner-product, and reduced-gradient consistency checks and are embedded into a GPU-resident discrete-adjoint workflow for freestream Mach-number and angle-of-attack inversion. These results suggest that verified explicit derivative kernels, supported by agent-assisted implementation, can provide a practical and structure-aware complement to general-purpose AD for derivative-intensive scientific computing.

----------

# Explicit Derivative Kernels for PINN Training

This folder contains the PyTorch reference implementation used for the full-PINN Adam training comparison between:

- `AD`: PyTorch automatic differentiation for coordinate derivatives;
- `ED`: explicit layer-wise derivative propagation for coordinate derivatives.

Both backends still use PyTorch autograd for gradients with respect to neural-network parameters during Adam optimization.

## Contents

```text
OpenSource_PyTorch_PINN_ED/
  README.md
  scripts/
    burgers_pinn_adam1000.py
    ns_pinn_adam1000.py
    ks_pinn_adam1000.py
  data/
    burgers/
      Burger.mat
    ks/
      ks.mat
```

The lid-driven Navier-Stokes case does not require an external data file; its collocation and boundary points are generated inside the script.

## Environment

The scripts require:

- Python 3.10 or newer
- PyTorch with CUDA support
- NumPy
- SciPy
- Matplotlib

Example installation:

```bash
pip install numpy scipy matplotlib torch
```

For GPU timing, run on a CUDA device. The scripts synchronize CUDA before and after timing and reset peak memory statistics inside each benchmark.

## Experiments

Each script runs a 1000-step Adam training benchmark for AD and ED.

### Burgers

```bash
python scripts/burgers_pinn_adam1000.py --run --plot --write-config
```

Configuration:

- network: MLP with tanh activation, layers `[2, 64, 64, 64, 64, 64, 64, 1]`
- viscosity: `0.01`
- IC points: `101`
- periodic BC points: `1000`
- PDE collocation points: `10000`
- data: `data/burgers/Burger.mat`

### Lid-driven Navier-Stokes

```bash
python scripts/ns_pinn_adam1000.py --run --plot --write-config
```

Configuration:

- network: MLP with tanh activation, layers `[2, 64, 64, 64, 64, 64, 64, 3]`
- outputs: `u, v, p`
- Reynolds number: `100`
- PDE collocation points: `10000`
- wall boundary points: `1499`
- lid boundary points: `499`

### Kuramoto-Sivashinsky

```bash
python scripts/ks_pinn_adam1000.py --run --plot --write-config
```

Configuration:

- architecture: JAXPI-style modified MLP
- hidden width: `256`
- hidden depth: `5`
- Fourier embedding dimension: `256`
- PDE collocation points: `4096`
- IC points: all `512` spatial grid points
- data: `data/ks/ks.mat`
- residual: `u_t + c1 u u_x + c2 u_xx + c4 u_xxxx`
- coefficients: `c1 = 5.0`, `c2 = 0.5`, `c4 = 0.005`

## Outputs

Each script writes results under:

```text
results/
  burgers/
  ns/
  ks/
```

Typical files include:

- `*_summary.csv`: AD/ED runtime, memory, final loss, and speedup;
- `*_history.csv`: recorded Adam loss history;
- `*_consistency.json`: initial AD-vs-ED derivative/loss/gradient consistency check;
- `figures/*_history.png`;
- `figures/*_history.tiff`.

Only PNG and TIFF figures are produced.

## Notes

- The benchmark measures complete PINN training, not residual-only evaluation.
- Warm-up steps are excluded from reported timing.
- The ED backend replaces coordinate-derivative AD only; parameter gradients are still computed by PyTorch reverse-mode autograd.
- The scripts use an all-points layout: all loss-block points are concatenated, predictions and coordinate derivatives are computed once, and the results are split to assemble the full PINN loss.
