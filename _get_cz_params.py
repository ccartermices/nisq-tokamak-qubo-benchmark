"""获取双比特门误差和链上比特的T1/T2。"""
import config
import numpy as np

p = config.make_platform(config.MACHINE_REAL)
cfg = p.download_config(machine=config.MACHINE_REAL)

# 双比特门
cz = cfg.get("twoQubitGate", {}).get("czGate", {})
print("=== CZ门参数 ===")
for k, v in cz.items():
    if isinstance(v, dict) and "param_list" in v:
        params = v["param_list"]
        print(f"  {k}: min={min(params):.6f}, max={max(params):.6f}, mean={sum(params)/len(params):.6f}, n={len(params)}")

# 链上4比特的T1/T2/读出误差
chain = [0, 6, 12, 18]
print(f"\n=== 链上比特 {chain} 的参数 ===")

# T1
t1_data = cfg["qubit"]["relatime"]["T1"]
t1_map = {int(q[1:]): v for q, v in zip(t1_data["qubit_used"], t1_data["param_list"])}
chain_t1 = [t1_map.get(q, 0) for q in chain]
print(f"T1 (us): {chain_t1}, mean={np.mean(chain_t1):.2f}")

# T2
t2_data = cfg["qubit"]["relatime"]["T2"]
t2_map = {int(q[1:]): v for q, v in zip(t2_data["qubit_used"], t2_data["param_list"])}
chain_t2 = [t2_map.get(q, 0) for q in chain]
print(f"T2 (us): {chain_t2}, mean={np.mean(chain_t2):.2f}")

# 读出误差
ro = cfg["readout"]["readoutArray"]["Readout Error"]
ro_map = {int(q[1:]): v/100 for q, v in zip(ro["qubit_used"], ro["param_list"])}
chain_ro = [ro_map.get(q, 0) for q in chain]
print(f"读出误差: {chain_ro}, mean={np.mean(chain_ro):.4f}")

# 单比特门误差
sq = cfg["qubit"]["singleQubit"]["gate error"]
sq_map = {int(q[1:]): v/100 for q, v in zip(sq["qubit_used"], sq["param_list"])}
chain_sq = [sq_map.get(q, 0) for q in chain]
print(f"单比特门误差: {chain_sq}, mean={np.mean(chain_sq):.6f}")

# 全芯片统计
print(f"\n=== 全芯片统计 ===")
print(f"T1 mean: {np.mean(t1_data['param_list']):.2f} us")
print(f"T2 mean: {np.mean(t2_data['param_list']):.2f} us")
print(f"读出误差 mean: {np.mean(ro['param_list']):.4f}%")
print(f"单比特门误差 mean: {np.mean(sq['param_list']):.4f}%")
