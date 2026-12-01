"""导出两个实例的完整可复现数值，并生成 LaTeX 表格行。"""
import json
import numpy as np

from plasma_model import (generate_synthetic_data, qubo_from_least_squares,
                          qubo_to_ising, energy_of_bitstring)

out = {}
for basis in ("poly", "box"):
    d = generate_synthetic_data(basis=basis, seed=42)
    Q = qubo_from_least_squares(d.A, d.d_noisy)
    h, J = qubo_to_ising(Q)
    const = 0.5 * np.trace(Q) + 0.25 * np.sum(np.triu(Q + Q.T, 1))
    spec = []
    for s in range(16):
        x = np.array([(s >> k) & 1 for k in range(4)], dtype=float)
        spec.append({"bits_x0x1x2x3": "".join(str(int(v)) for v in x),
                     "bitstring": format(s, "04b"),
                     "E_H": float(energy_of_bitstring(x, h, J)),
                     "E_with_const": float(energy_of_bitstring(x, h, J) + const),
                     "residual": float(np.linalg.norm(d.A @ x - d.d_noisy))})
    spec.sort(key=lambda r: r["E_H"])
    sv = np.linalg.svd(d.A, compute_uv=False)
    out[basis] = {
        "x_true": d.x_true.astype(int).tolist(),
        "probe_idx": d.probe_idx.tolist(),
        "A": d.A.tolist(), "d_clean": d.d_clean.tolist(), "d_noisy": d.d_noisy.tolist(),
        "Q": Q.tolist(), "h": h.tolist(),
        "J_upper": [float(J[i, j]) for i in range(4) for j in range(i + 1, 4)],
        "const": float(const), "singular_values": sv.tolist(),
        "cond": float(sv[0] / sv[-1]), "spectrum": spec,
        "gap": float(spec[1]["E_H"] - spec[0]["E_H"]),
        "gap_rel": float((spec[1]["E_H"] - spec[0]["E_H"]) / abs(spec[0]["E_H"])),
    }

with open("results/ppcf_instance_numbers.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)

for basis, v in out.items():
    print(f"\n=== {basis}: cond={v['cond']:.2f} gap={v['gap']:.4f} ({100*v['gap_rel']:.2f}%) ===")
    print("A =")
    for row in v["A"]:
        print("  " + " & ".join(f"{x:.6f}" for x in row) + r" \\")
    print("d_noisy = " + ", ".join(f"{x:.6f}" for x in v["d_noisy"]))
    print("h = " + ", ".join(f"{x:.8f}" for x in v["h"]))
    print("J = " + ", ".join(f"{x:.8f}" for x in v["J_upper"]))
    print("const = %.8f" % v["const"])
    print("spectrum:")
    for r in v["spectrum"]:
        print("  %s & %+.4f & %+.4f & %.4f \\\\" % (r["bitstring"], r["E_H"], r["E_with_const"], r["residual"]))
