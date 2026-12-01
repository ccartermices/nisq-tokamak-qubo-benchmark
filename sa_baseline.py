"""模拟退火（SA）与 L-BFGS-B 基线：在修正后的 poly / box 两个实例上统计成功率。

输入：results/ppcf_instance_numbers.json（poly、box 的 h、J、A、d）
输出：results/sa_baseline.json
"""
import json
import time

import numpy as np

from plasma_model import energy_of_bitstring, solve_classical_gradient


def sa(h, J, seed, n_sweeps=2000, T0=1.5, Tf=0.02):
    """单比特翻转 Metropolis 退火（几何降温），返回 (best_bits, best_E)。"""
    rng = np.random.default_rng(seed)
    n = len(h)
    bits = rng.integers(0, 2, size=n).astype(float)
    e = energy_of_bitstring(bits, h, J)
    best_bits, best_e = bits.copy(), e
    temps = T0 * (Tf / T0) ** (np.arange(n_sweeps) / (n_sweeps - 1))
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
    return best_bits, best_e


def main():
    d = json.load(open("results/ppcf_instance_numbers.json", encoding="utf-8"))
    out = {}
    for name in ("poly", "box"):
        v = d[name]
        h = np.array(v["h"])
        J = np.zeros((4, 4))
        k = 0
        for i in range(4):
            for j in range(i + 1, 4):
                J[i, j] = v["J_upper"][k]
                k += 1
        gs_e = v["spectrum"][0]["E_with_const"]
        gs_bits = np.array([int(c) for c in v["spectrum"][0]["bits_x0x1x2x3"]], dtype=float)

        succ, es, ts = 0, [], []
        for s in range(100):
            t0 = time.perf_counter()
            b, e = sa(h, J, s)
            ts.append(time.perf_counter() - t0)
            es.append(e)
            succ += int(np.array_equal(b, gs_bits))

        A = np.array(v["A"])
        dn = np.array(v["d_noisy"])
        g_succ, g_es = 0, []
        for s in range(20):
            g = solve_classical_gradient(A, dn, h, J, restarts=8, seed=s)
            g_es.append(g.energy)
            g_succ += int(np.array_equal(g.x_opt, gs_bits))

        out[name] = {
            "exact_E_H": gs_e,
            "exact_bits": v["spectrum"][0]["bits_x0x1x2x3"],
            "sa": {"n_runs": 100, "sweeps": 2000, "T0": 1.5, "Tf": 0.02,
                   "success_rate": succ / 100,
                   "E_mean": float(np.mean(es)), "E_std": float(np.std(es)),
                   "time_mean_s": float(np.mean(ts))},
            "lbfgsb": {"n_runs": 20, "restarts": 8,
                       "success_rate": g_succ / 20,
                       "E_mean": float(np.mean(g_es))},
        }
        print(name, json.dumps(out[name], indent=2))

    json.dump(out, open("results/sa_baseline.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
