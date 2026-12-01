"""查看天衍-176配置的所有顶层键和T1/T2位置。"""
import config
import json

p = config.make_platform(config.MACHINE_REAL)
cfg = p.download_config(machine=config.MACHINE_REAL)

print("=== 顶层键 ===")
for k in sorted(cfg.keys()):
    v = cfg[k]
    t = type(v).__name__
    if isinstance(v, dict):
        print(f"  {k}: dict({len(v)} keys) → {list(v.keys())[:8]}")
    elif isinstance(v, (list, str)):
        print(f"  {k}: {t}({len(v)})")
    else:
        print(f"  {k}: {t} = {v}")

# 深度搜索 T1/T2
print("\n=== 搜索 T1/T2 ===")
def find_keys(d, target, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else k
            if target.lower() in k.lower():
                print(f"  找到 '{p}': type={type(v).__name__}")
                if isinstance(v, dict):
                    print(f"    子键: {list(v.keys())[:8]}")
                    params = v.get("param_list", [])
                    if params:
                        print(f"    param_list: min={min(params):.4f}, max={max(params):.4f}, mean={sum(params)/len(params):.4f}")
            find_keys(v, target, p)

find_keys(cfg, "T1")
find_keys(cfg, "T2")
find_keys(cfg, "coherence")
find_keys(cfg, "fidelity")
