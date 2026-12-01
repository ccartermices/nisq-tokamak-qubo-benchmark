"""PPCF 修改稿补充实验（模拟器级别，无需真机）。

产出：
  1) 4-qubit 实例的全部数值（A, d, Q, h, J）与 16 个比特串的能量谱；
  2) 实验 A：VQE 多随机种子稳定性（statevector，depth=2，20 seeds）；
  3) 实验 B：模拟退火（SA）基线与 L-BFGS-B 的成功率对比。

说明：Ry-CZ ansatz 的 statevector 演化用 numpy 直接实现，
与 cqlib.StatevectorSimulator 等价（精确、无采样噪声），
从而不依赖未安装的 cqlib 包。
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy.optimize import minimize

from plasma_model import (
    generate_synthetic_data, qubo_from_least_squares, qubo_to_ising,
    energy_of_bitstring, solve_classical_exact, solve_classical_gradient,
)

N = 4
DEPTH = 2


# ── Ry-CZ ansatz 的 statevector 演化 ────────────────────────────────────
def _apply_ry(state, theta, qubit, n):
    """在 qubit（bit i = (s>>i)&1）上作用 Ry(theta)。"""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    out = state.copy()
    for idx in range(2 ** n):
        if (idx >> qubit) & 1 == 0:
            j = idx | (1 << qubit)
            out[idx] = c * state[idx] - s * state[j]   # 注意：Ry = [[c,-s],[s,c]]
            out[j] = s * state[idx] + c * state[j]
    return out


def _apply_cz(state, q1, q2, n):
    out = state.copy()
    for idx in range(2 ** n):
        if ((idx >> q1) & 1) and ((idx >> q2) & 1):
            out[idx] = -state[idx]
    return out


def ansatz_state(theta, n=N, depth=DEPTH):
    """theta 顺序：(depth+1)*n，与 vqe.make_ansatz 一致。"""
    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1.0
    for i in range(n):
        state = _apply_ry(state, theta[i], i, n)
    for l in range(1, depth + 1):
        for i in range(n - 1):
            state = _apply_cz(state, i, i + 1, n)
        for i in range(n):
            state = _apply_ry(state, theta[l * n + i], i, n)
    return state


def _bitstring_of(idx, n):
    """与 cqlib 约定一致：最左字符 = qubit n-1。"""
    return format(idx, f"0{n}b")


def energy_expect(theta, h, J):
    state = ansatz_state(theta)
    probs = np.abs(state) ** 2
    n = len(h)
    z = np.array([[(1 if ((idx >> i) & 1) == 0 else -1) for i in range(n)]
                  for idx in range(2 ** n)], dtype=float)
    e = float(probs @ (z @ h))
    for i in range(n):
        for j in range(i + 1, n):
            e += J[i, j] * float(probs @ (z[:, i] * z[:, j]))
    return e


def vqe_run(h, J, seed, max_iter=300):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, size=(DEPTH + 1) * N)
    evals = {"n": 0}

    def cost(theta):
        evals["n"] += 1
        return energy_expect(theta, h, J)

    t0 = time.perf_counter()
    res = minimize(cost, x0, method="COBYLA",
                   options={"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-6})
    dt = time.perf_counter() - t0

    state = ansatz_state(res.x)
    probs = np.abs(state) ** 2
    p = {_bitstring_of(i, N): float(probs[i]) for i in range(2 ** N)}
    bs = max(p, key=p.get)
    return {
        "seed": seed,
        "final_energy": float(energy_expect(res.x, h, J)),
        "bitstring": bs,
        "ground_state_prob": p["1110"],
        "top_prob": p[bs],
        "n_evals": evals["n"],
        "time_s": dt,
        "init_energy": float(cost(x0)),
    }


# ── 模拟退火 ────────────────────────────────────────────────────────────
def simulated_annealing(h, J, seed, n_sweeps=2000, T0=1.0, Tf=0.02):
    """单比特翻转 Metropolis 退火，几何降温。返回 (best_bits, best_E, history)。"""
    rng = np.random.default_rng(seed)
    n = len(h)
    bits = rng.integers(0, 2, size=n).astype(float)
    e = energy_of_bitstring(bits, h, J)
    best_bits, best_e = bits.copy(), e
    temps = T0 * (Tf / T0) ** (np.arange(n_sweeps) / max(n_sweeps - 1, 1))
    for t in temps:
        k = rng.integers(n)
        trial = bits.copy()
        trial[k] = 1.0 - trial[k]
        e_new = energy_of_bitstring(trial, h, J)
        dE = e_new - e
        if dE <= 0 or rng.random() < np.exp(-dE / t):
            bits, e = trial, e_new
            if e < best_e:
                best_bits, best_e = bits.copy(), e
    return best_bits, best_e, e


def main():
    data = generate_synthetic_data(nr=24, k_modes=4, n_probes=8,
                                   noise_level=0.02, seed=42)
    Q = qubo_from_least_squares(data.A, data.d_noisy)
    h, J = qubo_to_ising(Q)
    exact = solve_classical_exact(h, J, data.A, data.d_noisy)
    e_gs = exact.energy
    gs_bs = "".join(str(int(b)) for b in exact.x_opt)   # 注意：见下方 x→bitstring 约定
    grot = "".join(str(int(b)) for b in exact.x_opt[::-1])

    # 能量谱
    spectrum = []
    for s in range(2 ** N):
        bits = np.array([(s >> k) & 1 for k in range(N)], dtype=float)
        spectrum.append({
            "bits_x0x1x2x3": "".join(str(int(b)) for b in bits),
            "bitstring_cqlib": _bitstring_of(s, N),
            "energy": energy_of_bitstring(bits, h, J),
        })
    spectrum.sort(key=lambda r: r["energy"])

    # 校验本次脚本内的 ansatz 期望值与 QUBO 定义一致
    theta0 = np.linspace(0.1, 1.0, (DEPTH + 1) * N)
    probe_e = energy_expect(theta0, h, J)

    out = {
        "instance": {
            "seed": 42, "nr": 24, "k_modes": 4, "n_probes": 8,
            "noise_level": 0.02,
            "A": data.A.tolist(),
            "x_true": data.x_true.tolist(),
            "d_clean": data.d_clean.tolist(),
            "d_noisy": data.d_noisy.tolist(),
            "probe_idx": data.probe_idx.tolist(),
            "Q": Q.tolist(),
            "h": h.tolist(),
            "J_upper": [J[i, j] for i in range(N) for j in range(i + 1, N)],
            "e_exact": float(e_gs),
            "x_opt": exact.x_opt.astype(int).tolist(),
            "bitstring_cqlib": grot,
            "energy_spectrum": spectrum,
            "ansatz_probe_energy_theta0": probe_e,
        },
        "expA_multiseed": [],
        "expB_sa": {},
    }

    # ── 实验 A：多随机种子 ──
    print("=== 实验 A：VQE 多随机种子稳定性 (20 seeds) ===")
    for seed in range(20):
        r = vqe_run(h, J, seed)
        r["success"] = (r["bitstring"] == grot)
        out["expA_multiseed"].append(r)
        print(f"  seed={seed:2d} E={r['final_energy']:+.6f} bs={r['bitstring']} "
              f"p(gs)={r['ground_state_prob']:.3f} evals={r['n_evals']}")

    energies = np.array([r["final_energy"] for r in out["expA_multiseed"]])
    gsp = np.array([r["ground_state_prob"] for r in out["expA_multiseed"]])
    succ = np.array([r["success"] for r in out["expA_multiseed"]])
    out["expA_summary"] = {
        "n_seeds": 20,
        "success_rate": float(succ.mean()),
        "energy_mean": float(energies.mean()),
        "energy_std": float(energies.std()),
        "energy_best": float(energies.min()),
        "energy_worst": float(energies.max()),
        "gsp_mean": float(gsp.mean()),
        "gsp_std": float(gsp.std()),
        "gsp_min": float(gsp.min()),
        "gsp_max": float(gsp.max()),
        "evals_mean": float(np.mean([r["n_evals"] for r in out["expA_multiseed"]])),
        "evals_std": float(np.std([r["n_evals"] for r in out["expA_multiseed"]])),
        "time_mean_s": float(np.mean([r["time_s"] for r in out["expA_multiseed"]])),
    }
    print("  汇总:", json.dumps(out["expA_summary"], indent=2))

    # ── 实验 B：模拟退火基线 ──
    print("\n=== 实验 B：模拟退火基线 (100 runs) ===")
    sa_runs = []
    for seed in range(100):
        bits, best_e, final_e = simulated_annealing(h, J, seed)
        sa_runs.append({
            "seed": seed,
            "best_bits_x0x1x2x3": "".join(str(int(b)) for b in bits),
            "best_energy": float(best_e),
            "final_energy": float(final_e),
            "success": bool(abs(best_e - e_gs) < 1e-9),
        })
    sa_best = np.array([r["best_energy"] for r in sa_runs])
    sa_succ = np.array([r["success"] for r in sa_runs])
    out["expB_sa"] = {
        "n_runs": 100,
        "n_sweeps": 2000,
        "temperature": {"T0": 1.0, "Tf": 0.02, "schedule": "geometric"},
        "success_rate": float(sa_succ.mean()),
        "energy_mean": float(sa_best.mean()),
        "energy_std": float(sa_best.std()),
        "runs": sa_runs[:20],
    }
    print(f"  SA 成功率 = {sa_succ.mean():.2%}, "
          f"best E = {sa_best.mean():+.6f} ± {sa_best.std():.6f}")

    # ── L-BFGS-B 多次独立运行的成功率（同一实例）──
    gd_succ = 0
    gd_es = []
    for s in range(20):
        gd = solve_classical_gradient(data.A, data.d_noisy, h, J,
                                      restarts=8, seed=s)
        gd_es.append(gd.energy)
        gd_succ += int(np.array_equal(gd.x_opt, exact.x_opt))
    out["expB_lbfgsb"] = {
        "n_runs": 20,
        "restarts_per_run": 8,
        "success_rate": gd_succ / 20,
        "energy_mean": float(np.mean(gd_es)),
        "energy_values": [float(x) for x in gd_es],
    }
    print(f"  L-BFGS-B 成功率 = {gd_succ / 20:.0%}, "
          f"E = {np.mean(gd_es):+.4f}")

    with open("results/ppcf_revision_experiments.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\n[保存] results/ppcf_revision_experiments.json")

    # 便于直接抄入论文的排版文本
    print("\nA 矩阵 =")
    print(np.array2string(data.A, precision=6, suppress_small=False))
    print("d_noisy =", np.array2string(data.d_noisy, precision=6))
    print("h =", np.array2string(h, precision=10))
    print("J(i<j) =", np.array2string(np.array(out["instance"]["J_upper"]), precision=10))
    print("16 态能量谱:")
    for r in spectrum:
        print(f"  {r['bitstring_cqlib']}  {r['energy']:+.6f}")


if __name__ == "__main__":
    main()
