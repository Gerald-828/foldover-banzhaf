"""Fourier-energy decomposition of each utility and a check of the variance formulas.

    python spectrum.py [lr|mlp]      (needs the results of run_main.py)

For each setting: V = Var(U) over 4096 uniform subsets, sigma^2 = training noise (two trainings per
subset, noisy utilities only), E1 = sum_j (phi_j / 2)^2 = main-effect energy from the reference values.
Variance formulas (T = 2N trainings, p_4 = 1/(N - 3)):
    MSR             (4/T) (V - phi_i^2/4)
    paired          (8/T) (E1 - phi_i^2/4 + E_odd) + 4 sigma^2 / T
    ours            4 p E_odd + 4 sigma^2 / T
E_odd (odd interactions of order >= 3) is read off the MSE of ours; the MSEs of MSR and paired
sampling are then predicted with no fitted constant.  Adds the settings to results/spectrum.npy.
"""

import os
import sys

import numpy as np

import core as C

which = sys.argv[1] if len(sys.argv) > 1 else "lr"
if which == "lr":
    settings = [(d, n, u) for d in ["digits", "fashion", "synth", "adult"] for n in [500, 1000] for u in ["lr", "sgd"]]
else:
    settings = [(d, 1000, "det") for d in ["digits", "fashion", "synth", "adult"]] + \
               [("digits", 1000, "noisy"), ("fashion", 1000, "noisy")]
path = os.path.join(C.RESULTS, "spectrum.npy")
rows = np.load(path, allow_pickle=True).item() if os.path.exists(path) else {}

for name, n, util in settings:
    X, y, Xv, yv, Xt, yt, noisy = C.dataset(name, n)
    U = C.make_utility(util, X, y, Xv, yv)
    m = np.random.default_rng(7).random((4096, n)) < 0.5
    u = C.evaluate(U, m)
    s2 = np.mean((u - C.evaluate(U, m)) ** 2) / 2 if util in ("sgd", "noisy") else 0.0
    V = u.var()
    ref = np.load(os.path.join(C.RESULTS, "main", f"{name}_n{n}_{util}_ref.npz"))["b"]
    res = np.load(os.path.join(C.RESULTS, "main", f"{name}_n{n}_{util}.npy"), allow_pickle=True).item()
    N = C.hadamard_size(n)
    T = 2 * N
    E1, phi2 = np.sum(ref ** 2) / 4, np.mean(ref ** 2) / 4
    Eodd = max(res[T, "ours"]["mse"] - 4 * s2 / T, 0) * (N - 3) / 4
    pred_msr = 4 / T * (V - phi2)
    pred_pair = 8 / T * (E1 - phi2 + Eodd) + 4 * s2 / T
    rows[name, n, util] = dict(V=V, s2=s2, E1=E1, Eodd3=Eodd, Eeven=V - s2 - E1 - Eodd,
                               msr=res[T, "msr"]["mse"], pred_msr=pred_msr,
                               pair=res[T, "msr_pair"]["mse"], pred_pair=pred_pair)
    print(f"{name:8s} n={n:4d} {util:5s}: shares of V: main {E1 / V:.2f}  even {(V - s2 - E1 - Eodd) / V:.2f}  "
          f"odd>=3 {Eodd / V:.3f}  noise {s2 / V:.2f} | MSR {res[T, 'msr']['mse']:.2e} pred {pred_msr:.2e} | "
          f"paired {res[T, 'msr_pair']['mse']:.2e} pred {pred_pair:.2e}", flush=True)
    np.save(path, rows, allow_pickle=True)
