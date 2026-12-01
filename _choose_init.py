"""用修正后的哈密顿量做多随机种子 VQE，选择真机初值与 ansatz 深度。"""
import json
import numpy as np

from plasma_model import generate_synthetic_data, qubo_from_least_squares, qubo_to_ising
from vqe import make_ansatz, assign_params, vqe_simulator, expectation_from_probs
from cqlib.simulator import StatevectorSimulator

data = generate_synthetic_data(seed=42)
Q = qubo_from_least_squares(data.A, data.d_noisy)
h, J = qubo_to_ising(Q)

out = {}
for depth in (1, 2):
    rows = []
    for seed in range(10):
        r = vqe_simulator(h, J, data.A, data.d_noisy, depth=depth,
                          max_iter=300, seed=seed, verbose=False)
        ansatz, params = make_ansatz(4, depth)
        c = assign_params(ansatz, params, r.optimal_params)
        probs = StatevectorSimulator(c).probs()
        rows.append({
            "seed": seed,
            "energy": float(r.optimal_energy),
            "bitstring": r.optimal_bitstring,
            "p_ground": float(probs.get("0110", 0.0)),
            "n_evals": int(r.n_circuit_evals),
            "params": [float(x) for x in r.optimal_params],
        })
    best = min(rows, key=lambda x: (x["bitstring"] != "0110", x["energy"]))
    out[depth] = {"rows": rows, "best": best,
                  "success": float(np.mean([x["bitstring"] == "0110" for x in rows])),
                  "p_ground_min": float(min(x["p_ground"] for x in rows)),
                  "p_ground_mean": float(np.mean([x["p_ground"] for x in rows]))}
    print(f"depth={depth}: 成功率={out[depth]['success']:.0%}  "
          f"P(0110) 均值={out[depth]['p_ground_mean']:.4f}  "
          f"最优 seed={best['seed']} E={best['energy']:+.5f} bs={best['bitstring']}")

with open("results/ppcf_init.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("[保存] results/ppcf_init.json")
