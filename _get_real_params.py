"""从天衍平台直接获取 tianyan176 真实参数，用于论文校正。"""
import json
import config

p = config.make_platform(config.MACHINE_REAL)
cfg = p.download_config(machine=config.MACHINE_REAL)

# 提取关键参数
overview = cfg.get("overview", {})
qubits = overview.get("qubits", [])
couplers = overview.get("couplers", [])
coupler_map = overview.get("coupler_map", {})

print("=== 天衍-176 真实参数 ===")
print(f"比特数: {len(qubits)}")
print(f"耦合器数: {len(couplers)}")
print(f"校准时间: {cfg.get('calibrationTime', 'N/A')}")

# 读出误差
readout = cfg.get("readout", {}).get("readoutArray", {})
for key, val in readout.items():
    print(f"\n读出指标 [{key}]:")
    params = val.get("param_list", [])
    qnames = val.get("qubit_used", [])
    if params and qnames:
        print(f"  比特数: {len(qnames)}")
        print(f"  参数范围: min={min(params):.4f}, max={max(params):.4f}, mean={sum(params)/len(params):.4f}")
        # 显示前5个
        for q, v in list(zip(qnames, params))[:5]:
            print(f"    {q}: {v}")

# 单比特门参数
singleq = cfg.get("qubit", {}).get("singleQubit", {})
for key, val in singleq.items():
    print(f"\n单比特门指标 [{key}]:")
    params = val.get("param_list", [])
    qnames = val.get("qubit_used", [])
    if params:
        print(f"  参数范围: min={min(params):.6f}, max={max(params):.6f}, mean={sum(params)/len(params):.6f}")

# 双比特门参数
twoq = cfg.get("qubit", {}).get("twoQubit", {})
for key, val in twoq.items():
    print(f"\n双比特门指标 [{key}]:")
    params = val.get("param_list", [])
    qnames = val.get("qubit_used", [])
    if params:
        print(f"  参数范围: min={min(params):.6f}, max={max(params):.6f}, mean={sum(params)/len(params):.6f}")

# T1/T2
t1 = cfg.get("qubit", {}).get("T1", {})
t2 = cfg.get("qubit", {}).get("T2", {})
for label, tdata in [("T1", t1), ("T2", t2)]:
    params = tdata.get("param_list", [])
    qnames = tdata.get("qubit_used", [])
    if params:
        print(f"\n{label}:")
        print(f"  比特数: {len(qnames)}")
        print(f"  范围: min={min(params):.2f} us, max={max(params):.2f} us, mean={sum(params)/len(params):.2f} us")

# 保存完整配置
config.save_result("tianyan176_full_config", {
    "n_qubits": len(qubits),
    "n_couplers": len(couplers),
    "calibration_time": cfg.get("calibrationTime"),
    "qubit_list": qubits,
    "n_copuler_map_entries": len(coupler_map),
})
print("\n[OK] 完整配置已保存到 results/tianyan176_full_config.json")
