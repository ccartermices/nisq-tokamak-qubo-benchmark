"""核查 qubo_to_ising 的正确性，并用正确哈密顿量重算关键结果。"""
import json
import numpy as np
from plasma_model import (generate_synthetic_data, qubo_from_least_squares,
                          qubo_to_ising, energy_of_bitstring, solve_classical_exact)

data = generate_synthetic_data(seed=42)
A, dd = data.A, data.d_noisy
Q = qubo_from_least_squares(A, dd)

# 正确的 QUBO(上三角约定) 与正确 Ising 系数
Qc = np.zeros((4, 4))
for i in range(4):
    Qc[i, i] = Q[i, i]
    for j in range(i + 1, 4):
        Qc[i, j] = 2 * Q[i, j]
h = np.array([-Qc[i, i] / 2 - 0.25 * (sum(Qc[i, j] for j in range(i + 1, 4))
                                      + sum(Qc[j, i] for j in range(0, i))) for i in range(4)])
J = np.zeros((4, 4))
for i in range(4):
    for j in range(i + 1, 4):
        J[i, j] = Qc[i, j] / 4
const = sum(Qc[i, i] / 2 for i in range(4)) + sum(Qc[i, j] / 4 for i in range(4) for j in range(i + 1, 4))

h_bug, J_bug = qubo_to_ising(Q)
print("h (代码给出的, 错误)   =", np.round(h_bug, 6))
print("h (正确推导)           =", np.round(h, 6))
print("const =", round(const, 6))

rows = []
for s in range(16):
    x = np.array([(s >> k) & 1 for k in range(4)], dtype=float)
    z = 1 - 2 * x
    e_new = float(h @ z + sum(J[i, j] * z[i] * z[j] for i in range(4) for j in range(i + 1, 4)))
    e_old = energy_of_bitstring(x, h_bug, J_bug)
    resid = float(np.linalg.norm(A @ x - dd))
    rows.append((format(s, "04b"), e_new + const, e_old, resid))
rows.sort(key=lambda t: t[1])
print("\nbitstring | 正确E | 原论文E | 残差")
for r in rows:
    print("  %s   %+8.4f   %+8.4f   %.4f" % r)

# 硬件计数在正确 H 下的评价（λ=1 原始计数 = 未读出缓解）
exp3 = json.load(open("results/exp3_real_hardware.json", encoding="utf-8"))
counts = exp3["zne_vqe"]["extra"]["per_scale_counts"][0]
tot = sum(counts.values())
def e_of(bs):
    z = np.array([1 if bs[-1 - i] == "0" else -1 for i in range(4)], dtype=float)
    return float(h @ z + sum(J[i, j] * z[i] * z[j] for i in range(4) for j in range(i + 1, 4))) + const
e_hw_new = sum(c * e_of(bs) for bs, c in counts.items()) / tot
e_hw_old = sum(c * energy_of_bitstring(np.array([int(bs[-1 - i]) for i in range(4)], float), h_bug, J_bug)
               for bs, c in counts.items()) / tot
print("\n硬件 λ=1 分布: 正确H 能量=%.4f, 原论文H 能量=%.4f" % (e_hw_new, e_hw_old))
print("argmax =", max(counts, key=counts.get), " P(0110)=%.4f  P(1110)=%.4f"
      % (counts.get("0110", 0) / tot, counts.get("1110", 0) / tot))

# 正确哈密顿量下的模拟器 VQE（复用 revision 脚本的自实现 ansatz）
import revision_experiments as rx
res = []
for seed in range(5):
    r = rx.vqe_run(h, J, seed)
    res.append(r)
    print("  VQE seed=%d E=%+.4f bs=%s p=%.3f" % (seed, r["final_energy"], r["bitstring"], r["ground_state_prob"]))
sa = []
for seed in range(20):
    b, be, _ = rx.simulated_annealing(h, J, seed)
    sa.append((be, "".join(str(int(v)) for v in b)))
print("SA 最优值样本:", sorted(sa)[:3])
