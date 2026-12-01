"""器件校准噪声模型：对 box 实例的最优量子线路做密度矩阵模拟。

噪声参数取自 2026-12-01 的天衍-176 校准（单比特门 0.13%、CZ 1.06%、
读出误差 4.11/1.77/6.60/4.88%）。输出：
  results/noise_model_projection.json
包含理想/仅读出/门噪声+读出/缓解后的 P(gt)、能量误差、argmax，以及
CZ 重复 k=1,2,3 时的 ZNE 行为。
"""
import json

import numpy as np

from plasma_model import energy_of_bitstring

N = 4
P1 = 0.0013
P2 = 0.0106
READOUT = [0.0411, 0.0177, 0.0660, 0.0488]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def op_on(qubit, mat, n=N):
    ops = [I2] * n
    ops[qubit] = mat
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def apply_gate(rho, qubit, mat):
    u = op_on(qubit, mat)
    return u @ rho @ u.conj().T


def depolarize(rho, p, qubits):
    """单比特(1 个 qubit)或双比特(2 个 qubits)去极化。"""
    if len(qubits) == 1:
        paulis = (X, Y, Z)
        noise = sum(op_on(qubits[0], P) @ rho @ op_on(qubits[0], P).conj().T
                    for P in paulis)
        return (1 - p) * rho + p / 3.0 * noise
    paulis = [P for P in (I2, X, Y, Z)]
    noise = np.zeros_like(rho)
    count = 0
    for a in paulis:
        for b in paulis:
            if a is I2 and b is I2:
                continue
            u = np.kron(a, b)
            u_full = np.eye(1)
            # 按 qubit 顺序放置：qubits[1] 为低位
            full = np.eye(2 ** N, dtype=complex)
            # 构造 4x4 作用于 (q_hi, q_lo)
            hi, lo = max(qubits), min(qubits)
            ops = [I2] * N
            ops[hi] = a
            ops[lo] = b
            mat = ops[0]
            for o in ops[1:]:
                mat = np.kron(mat, o)
            noise += mat @ rho @ mat.conj().T
            count += 1
    return (1 - p) * rho + p / count * noise


def cz_layer(rho, repeats=1):
    for _ in range(repeats):
        for i in range(N - 1):
            hi, lo = i + 1, i
            diag = np.ones(2 ** N, dtype=complex)
            for idx in range(2 ** N):
                if ((idx >> hi) & 1) and ((idx >> lo) & 1):
                    diag[idx] = -1.0
            rho = diag[:, None] * rho * diag[None, :]
            rho = depolarize(rho, P2, (hi, lo))
    return rho


def ansatz_rho(theta, cz_repeats=1):
    rho = np.zeros((2 ** N, 2 ** N), dtype=complex)
    rho[0, 0] = 1.0
    for q in range(N):
        rho = apply_gate(rho, q, ry(theta[q]))
        rho = depolarize(rho, P1, (q,))
    rho = cz_layer(rho, cz_repeats)
    for q in range(N):
        rho = apply_gate(rho, q, ry(theta[N + q]))
        rho = depolarize(rho, P1, (q,))
    return rho


def readout_matrix():
    M = np.zeros((2 ** N, 2 ** N))
    for b in range(2 ** N):
        for a in range(2 ** N):
            prob = 1.0
            for q in range(N):
                ab, bb = (a >> q) & 1, (b >> q) & 1
                prob *= (1 - READOUT[q]) if ab == bb else READOUT[q]
            M[a, b] = prob
    return M


def entropy_energy(probs, h, J):
    return float(sum(p * energy_of_bitstring(
        np.array([(idx >> i) & 1 for i in range(N)], dtype=float), h, J)
        for idx, p in enumerate(probs) if p > 0))


def bits(idx):
    return "".join(str((idx >> i) & 1) for i in range(N - 1, -1, -1))


def main():
    nums = json.load(open("results/ppcf_instance_numbers.json", encoding="utf-8"))
    box = nums["box"]
    h, J = np.array(box["h"]), np.zeros((N, N))
    k = 0
    for i in range(N):
        for j in range(i + 1, N):
            J[i, j] = box["J_upper"][k]
            k += 1

    params = json.load(open("results/path2_eval.json", encoding="utf-8"))[
        "box"]["depths"]["1"]["best"]["params"]
    theta = np.array(params)

    M = readout_matrix()
    Minv = np.linalg.inv(M)
    out = {}
    gt_bits = np.array([int(c) for c in box["spectrum"][0]["bits_x0x1x2x3"]], float)
    e0 = box["spectrum"][0]["E_H"]

    for label, reps in (("lambda1", 1), ("lambda2", 2), ("lambda3", 3)):
        rho = ansatz_rho(theta, reps)
        p_true = np.real(np.diag(rho))
        p_true = np.clip(p_true, 0, None)
        p_true /= p_true.sum()
        p_obs = M @ p_true
        rng = np.random.default_rng(7)
        shots = 10000
        counts = rng.multinomial(shots, p_obs)
        p_obs_hat = counts / shots
        p_mit_raw = Minv @ p_obs_hat
        neg_mass = float(-p_mit_raw[p_mit_raw < 0].sum())
        p_mit = np.clip(p_mit_raw, 0, None)
        p_mit /= p_mit.sum()
        gt_idx = int("".join(str(int(v)) for v in gt_bits), 2)
        top_obs = int(np.argmax(p_obs_hat))
        top_mit = int(np.argmax(p_mit))
        out[label] = {
            "P_gt_true": float(p_true[gt_idx]),
            "P_gt_observed": float(p_obs_hat[gt_idx]),
            "P_gt_mitigated": float(p_mit[gt_idx]),
            "top_observed": bits(top_obs),
            "top_mitigated": bits(top_mit),
            "E_true": entropy_energy(p_true, h, J),
            "E_observed": entropy_energy(p_obs_hat, h, J),
            "E_mitigated": entropy_energy(p_mit, h, J),
            "E_ideal": energy_of_bitstring(gt_bits, h, J),
            "argmax_true": bits(int(np.argmax(p_true))),
            "top_prob_observed": float(p_obs_hat[top_obs]),
            "top_prob_mitigated": float(p_mit[top_mit]),
            "negative_mass_clipped": neg_mass,
            "n_negative_entries": int((p_mit_raw < 0).sum()),
        }
        r = out[label]
        print(f"{label}: P(gt) true={r['P_gt_true']:.4f} obs={r['P_gt_observed']:.4f} "
              f"mit={r['P_gt_mitigated']:.4f} | top obs={r['top_observed']} "
              f"mit={r['top_mitigated']} | E true={r['E_true']:.4f} "
              f"obs={r['E_observed']:.4f} mit={r['E_mitigated']:.4f} "
              f"ideal={r['E_ideal']:.4f} | clipped mass={neg_mass:.4f}")

    es = [out[f"lambda{i}"]["E_mitigated"] for i in (1, 2, 3)]
    out["zne"] = {"scales": [1, 2, 3], "energies": es,
                  "E0_quadratic": float(np.polyfit([1, 2, 3], es, 2)[2])}
    print("ZNE E(0) =", out["zne"]["E0_quadratic"])
    json.dump(out, open("results/noise_model_projection.json", "w", encoding="utf-8"),
              indent=2)


if __name__ == "__main__":
    main()
