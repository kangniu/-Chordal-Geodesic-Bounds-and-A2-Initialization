# MATLAB experiments

Run a fast verification suite from MATLAB with:

```matlab
cd matlab
outputs = run_all_experiments("quick"); % verification
outputs = run_all_experiments("full");  % paper settings
```

The driver writes reproducible tables to `results/` and vector PDF figures to
`figures/`. Random seeds are fixed in the driver. The implementation uses the
canonical Grassmann metric, exact exponential/logarithm formulas inside the
injectivity region, projected central finite differences for the local
Hessian, and Armijo safeguarding where global behavior is tested.

The full driver currently runs eight experiment blocks:

1. Distance bounds and local asymptotics.
2. Local Hessian spectrum and fixed-step scans.
3. A2 initialization and safeguarded hybrid iteration.
4. Exponential map versus QR retraction.
5. Basic scalability.
6. Competitive solver benchmark: RGD-Armijo, RCG, Riemannian L-BFGS, RTR,
   A2-RGD, A2-hybrid, random multi-start, and optional Manopt CG/TR if Manopt
   is on the MATLAB path.
7. Expanded scalability over `n`, `p`, and `N`, including `n = 1000` in full
   mode.
8. Application-style subspace averaging. If `data/application_subspaces.mat`
   exists and contains `subspaces` with size `n x p x N`, it is used. Otherwise
   the driver builds deterministic heat-equation/model-reduction-style
   snapshot subspaces so the code remains runnable without external data.

Main new outputs:

- `results/solver_benchmark.csv` and `results/solver_benchmark_summary.csv`
- `results/expanded_scalability.csv` and `results/expanded_scalability_summary.csv`
- `results/application_subspaces.csv` and `results/application_subspaces_summary.csv`
- `figures/solver_benchmark_boxplots.pdf`
- `figures/expanded_scalability.pdf`
- `figures/application_subspaces_boxplot.pdf`

`quick` mode is meant for syntax and smoke testing. `full` mode uses many more
repetitions and larger dimensions, so it can take substantially longer.
