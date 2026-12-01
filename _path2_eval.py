"""路径 2 评估：良态基（box/hat）实例上的 VQE 稳定性与经典对比。"""
import json
import numpy as np

from plasma_model import (generate_synthetic_data, qubo_from_least_squares,
                          qubo_to_ising, solve_classical_exact, solve_classical_gradient)
from vqe import vqe_simulator, make_ansatz, assign_params
from cqlib.simulator import StatevectorSimulator

N = 4
out = {}
for basis in ("box", "hat"):
    data = generate_synthetic_data(basis=basis, seed=42)
    h, J = qubo_to_ising(qubo_from_least_squares(data.A, data.d_noisy))
    gt = "".join(str(int(v)) for v in data.x_true[::-1])
    res = {"x_true": gt, "depths": {}, "instances": []}

    for depth in (1, 2):
        rows = []
        for seed in range(10):
            r = vqe_simulator(h, J, data.A, data.d_noisy, depth=depth,
                              max_iter=300, seed=seed, verbose=False)
            a, p = make_ansatz(N, depth)
            probs = StatevectorSimulator(assign_params(a, p, r.optimal_params)).probs()
            rows.append({"seed": seed, "E": float(r.optimal_energy),
                         "bs": r.optimal_bitstring, "p": float(probs.get(gt, 0.0)),
                         "params": [float(v) for v in r.optimal_params]})
        ok = [x for x in rows if x["bs"] == gt]
        res["depths"][depth] = {
            "success": len(ok) / len(rows),
            "p_mean": float(np.mean([x["p"] for x in rows])),
            "p_min": float(np.min([x["p"] for x in rows])),
            "best": min(rows, key=lambda x: (x["bs"] != gt, x["E"])),
            "rows": rows,
        }
        print(f"{basis} d={depth}: 成功率={len(ok)/len(rows):.0%} "
              f"P_gt 均值={res['depths'][depth]['p_mean']:.3f} "
              f"最小={res['depths'][depth]['p_min']:.3f}")

    # 10 实例：精确 / 梯度 / VQE(d=1)
    vqe_ok = gd_ok = ex_ok = 0
    for s in range(10):
        d2 = generate_synthetic_data(basis=basis, seed=100 + s)
        h2, J2 = qubo_to_ising(qubo_from_least_squares(d2.A, d2.d_noisy))
        ex = solve_classical_exact(h2, J2, d2.A, d2.d_noisy)
        gd = solve_classical_gradient(d2.A, d2.d_noisy, h2, J2, restarts=8, seed=s)
        vq = vqe_simulator(h2, J2, d2.A, d2.d_noisy, depth=1, max_iter=300,
                           seed=s, verbose=False)
        gt2 = "".join(str(int(v)) for v in d2.x_true[::-1])
        ex_ok += np.array_equal(ex.x_opt, d2.x_true)
        gd_ok += np.array_equal(gd.x_opt, d2.x_true)
        vqe_ok += (vq.optimal_bitstring == gt2)
        res["instances"].append({"seed": 100 + s, "gt": gt2,
                                 "exact": ex.x_opt.astype(int).tolist(),
                                 "grad": gd.x_opt.astype(int).tolist(),
                                 "vqe": vq.optimal_bitstring,
                                 "exact_ok": bool(np.array_equal(ex.x_opt, d2.x_true)),
                                 "grad_ok": bool(np.array_equal(gd.x_opt, d2.x_true)),
                                 "vqe_ok": bool(vq.optimal_bitstring == gt2)})
    res["summary_10"] = {"exact": ex_ok / 10, "grad": gd_ok / 10, "vqe": vqe_ok / 10}
    print(f"{basis} 10 实例: exact={ex_ok}/10  grad={gd_ok}/10  vqe={vqe_ok}/10")
    out[basis] = res

with open("results/path2_eval.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print("[保存] results/path2_eval.json")
