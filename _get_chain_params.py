"""获取链上比特的T1/T2。"""
import config
import numpy as np

p = config.make_platform(config.MACHINE_REAL)
cfg = p.download_config(machine=config.MACHINE_REAL)

chain = [0, 6, 12, 18]

# T1
t1_data = cfg["qubit"]["relatime"]["T1"]
t1_map = {}
for q, v in zip(t1_data["qubit_used"], t1_data["param_list"]):
    try:
        t1_map[int(q[1:])] = float(v)
    except (ValueError, TypeError):
        pass
chain_t1 = [t1_map.get(q, 0) for q in chain]
print(f"链上 T1 (us): {chain_t1}, mean={np.mean(chain_t1):.2f}")

# T2
t2_data = cfg["qubit"]["relatime"]["T2"]
t2_map = {}
for q, v in zip(t2_data["qubit_used"], t2_data["param_list"]):
    try:
        t2_map[int(q[1:])] = float(v)
    except (ValueError, TypeError):
        pass
chain_t2 = [t2_map.get(q, 0) for q in chain]
print(f"链上 T2 (us): {chain_t2}, mean={np.mean(chain_t2):.2f}")

# 读出误差
ro = cfg["readout"]["readoutArray"]["Readout Error"]
ro_map = {}
for q, v in zip(ro["qubit_used"], ro["param_list"]):
    try:
        ro_map[int(q[1:])] = float(v) / 100.0
    except (ValueError, TypeError):
        pass
chain_ro = [ro_map.get(q, 0) for q in chain]
print(f"链上读出误差: {[f'{r:.4f}' for r in chain_ro]}, mean={np.mean(chain_ro):.4f}")

# 单比特门误差
sq = cfg["qubit"]["singleQubit"]["gate error"]
sq_map = {}
for q, v in zip(sq["qubit_used"], sq["param_list"]):
    try:
        sq_map[int(q[1:])] = float(v) / 100.0
    except (ValueError, TypeError):
        pass
chain_sq = [sq_map.get(q, 0) for q in chain]
print(f"链上单比特门误差: {[f'{r:.6f}' for r in chain_sq]}, mean={np.mean(chain_sq):.6f}")

# 全芯片
print(f"\n全芯片 T1 mean: {np.mean(t1_data['param_list']):.2f} us")
print(f"全芯片 T2 mean: {np.mean(t2_data['param_list']):.2f} us")
print(f"全芯片读出误差 mean: {np.mean(ro['param_list']):.4f}%")
print(f"全芯片单比特门误差 mean: {np.mean(sq['param_list']):.4f}%")

# CZ门误差
cz = cfg.get("twoQubitGate", {}).get("czGate", {})
for k, v in cz.items():
    if isinstance(v, dict) and "param_list" in v:
        params = v["param_list"]
        try:
            nums = [float(x) for x in params]
            print(f"全芯片 CZ {k} mean: {np.mean(nums):.4f}%")
        except (ValueError, TypeError):
            pass
