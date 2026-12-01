"""在良态（box 基）实例上跑真机 VQE + ZNE，保存完整原始计数。"""
import json
import numpy as np

import config
from plasma_model import (generate_synthetic_data, qubo_from_least_squares,
                          qubo_to_ising, energy_of_bitstring)
from vqe import vqe_real_hardware, vqe_real_hardware_zne, expectation_from_counts

DEPTH = 1
SHOTS = 10000
MAX_ITER = 15

data = generate_synthetic_data(basis="box", seed=42)
h, J = qubo_to_ising(qubo_from_least_squares(data.A, data.d_noisy))
gt = "".join(str(int(v)) for v in data.x_true[::-1])

with open("results/path2_eval.json", encoding="utf-8") as fh:
    init = json.load(fh)["box"]["depths"][str(DEPTH)]["best"]["params"]

chain = json.load(open("results/tianyan176_chain.json", encoding="utf-8"))["chain"]
platform = config.make_platform(config.MACHINE_REAL)

print(f"真机链: {chain}  depth={DEPTH}  shots={SHOTS}  max_iter={MAX_ITER}")
r = vqe_real_hardware(platform, h, J, data.A, data.d_noisy,
                      machine=config.MACHINE_REAL, qubit_indices=chain,
                      depth=DEPTH, shots=SHOTS, max_iter=MAX_ITER,
                      init_params=init, readout_mitigate=True, verbose=True)

z = vqe_real_hardware_zne(platform, h, J, data.A, data.d_noisy,
                          machine=config.MACHINE_REAL, qubit_indices=chain,
                          optimal_params=r.optimal_params, depth=DEPTH,
                          shots=SHOTS, zne_scales=(1, 2, 3),
                          readout_mitigate=True, verbose=True)

out = {
    "instance": {"basis": "box", "x_true": data.x_true.tolist(),
                 "bitstring_truth": gt,
                 "h": h.tolist(),
                 "J_upper": [J[i, j] for i in range(4) for j in range(i + 1, 4)],
                 "A": data.A.tolist(), "d": data.d_noisy.tolist()},
    "vqe": {"energy": r.optimal_energy, "bitstring": r.optimal_bitstring,
            "x": r.optimal_x.tolist(), "params": [float(v) for v in r.optimal_params],
            "history": r.energy_history, "extra": r.extra},
    "zne": {"e_zero": z.optimal_energy, "lambda_energies": z.extra["zne_energies"],
            "lambda1_energy": z.extra["lambda1_energy"],
            "counts": z.extra["per_scale_counts"],
            "extra": z.extra},
}
with open("results/hw_box.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, default=str)

print("\n=== 真机结果 ===")
print("VQE 能量=%.4f  比特串=%s  (真值 %s)" % (r.optimal_energy, r.optimal_bitstring, gt))
print("ZNE E(0)=%.4f  λ能量=%s" % (z.optimal_energy, np.round(z.extra["zne_energies"], 4)))
e_gs = min(energy_of_bitstring(np.array([(s >> k) & 1 for k in range(4)], float), h, J)
           for s in range(16))
print("精确基态能量=%.4f  误差=%.2f%%" % (e_gs, 100 * abs(r.optimal_energy - e_gs) / abs(e_gs)))
for lam, c in zip((1, 2, 3), z.extra["per_scale_counts"]):
    tot = sum(c.values())
    print(f"  λ={lam}: P(gt)=%.4f  P(top)=%.4f  top=%s" % (
        c.get(gt, 0) / tot, max(c.values()) / tot, max(c, key=c.get)))
