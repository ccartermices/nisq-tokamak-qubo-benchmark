"""真机单次提交测试：用模拟器最优参数构造电路，提交到 tianyan176 验证。"""
import json
import time
from pathlib import Path

import numpy as np

import config
from vqe import (build_ansatz_with_values, _submit_and_get_counts,
                 expectation_from_counts, top_bitstring, bitstring_to_x,
                 mitigate_readout_independent, load_readout_errors)


def main():
    with open("results/exp1_classical.json", encoding="utf-8") as f:
        exp1 = json.load(f)
    with open("results/exp2_simulator_vqe.json", encoding="utf-8") as f:
        exp2 = json.load(f)
    with open("results/tianyan176_chain.json", encoding="utf-8") as f:
        chain_info = json.load(f)

    h = np.array(exp1["ising"]["h"])
    n = exp1["ising"]["n_bits"]
    J = np.zeros((n, n))
    upper = exp1["ising"]["J_upper"]
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            J[i, j] = upper[idx]
            idx += 1

    optimal_params = np.array(exp2["vqe_result"]["optimal_params"])
    depth = exp2["config"]["depth"]
    classical_e = exp1["classical_exact"]["energy"]
    sim_e = exp2["vqe_result"]["optimal_energy"]
    sim_bs = exp2["vqe_result"]["optimal_bitstring"]
    qubit_indices = chain_info["chain"]

    print("=== 真机单次提交测试 ===")
    print(f"Ising: n={n}, h={np.round(h, 4)}")
    print(f"物理比特链: {qubit_indices}")
    print(f"模拟器最优参数: {np.round(optimal_params, 4)}")
    print(f"经典精确能量: {classical_e:.4e}")
    print(f"模拟器VQE能量: {sim_e:.4e}  bitstring={sim_bs}")

    # 用模拟器最优参数构造电路（映射到物理比特链）
    c = build_ansatz_with_values(n, depth, optimal_params, cz_scale=1,
                                  qubit_indices=qubit_indices)
    print(f"\nQCIS 电路 ({len(c.qcis.splitlines())} 行):")
    print(c.qcis)

    # 提交到 tianyan176
    print(f"\n=== 提交到 {config.MACHINE_REAL} (shots=10000) ===")
    platform = config.make_platform(config.MACHINE_REAL)

    # 取链上比特的读出误差
    readout_err = load_readout_errors(platform, config.MACHINE_REAL, qubit_indices)
    if readout_err:
        print(f"链上比特读出误差: {np.round(readout_err, 4)} "
              f"(平均={np.mean(readout_err):.4f})")

    t0 = time.perf_counter()
    counts = _submit_and_get_counts(platform, c.qcis, shots=10000,
                                     machine=config.MACHINE_REAL, max_wait=600)
    dt = time.perf_counter() - t0

    sorted_counts = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8])
    print(f"返回计数 (前8): {sorted_counts}")
    print(f"总计数: {sum(counts.values())}  wall time = {dt:.1f}s")

    # 计算能量（原始）
    e_raw = expectation_from_counts(counts, h, J)
    bs_raw = top_bitstring(counts)

    # 计算能量（读出缓解后）
    e_mit = e_raw
    bs_mit = bs_raw
    if readout_err:
        counts_mit = mitigate_readout_independent(counts, readout_err, n)
        e_mit = expectation_from_counts(counts_mit, h, J)
        bs_mit = top_bitstring(counts_mit)
        print(f"读出缓解后计数 (前8): "
              f"{dict(sorted(counts_mit.items(), key=lambda kv: -kv[1])[:8])}")

    print(f"\n真机原始结果: bitstring={bs_raw}, E={e_raw:.4e}")
    if readout_err:
        print(f"真机缓解结果: bitstring={bs_mit}, E={e_mit:.4e}")
    print(f"经典精确能量:   {classical_e:.4e}  (bitstring={sim_bs})")
    print(f"模拟器VQE能量:  {sim_e:.4e}  (bitstring={sim_bs})")
    print(f"\n与经典精确能量差异: 原始 |dE|={abs(e_raw - classical_e):.4e}", end="")
    if readout_err:
        print(f"  缓解 |dE|={abs(e_mit - classical_e):.4e}")
    else:
        print()
    print(f"bitstring 与模拟器一致: 原始={bs_raw == sim_bs}", end="")
    if readout_err:
        print(f"  缓解={bs_mit == sim_bs}")
    else:
        print()


if __name__ == "__main__":
    main()
