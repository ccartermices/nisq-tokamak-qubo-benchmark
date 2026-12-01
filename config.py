"""实验全局配置：API 密钥、天衍平台、本机协同环境统一在此初始化。

本文件把“远程天衍量子云”和“本地经典/模拟器”两侧的连接对象都准备好，
后续四个实验直接复用，避免重复登录与重复读取密钥。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from cqlib import TianYanPlatform

# ── 路径 ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
APIKEY_FILE = BASE_DIR / "apikey.txt"
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── 量子资源 ────────────────────────────────────────────────────────────
# 真机：天衍-176（66 比特、110 耦合、原生 CZ 两比特门）
MACHINE_REAL = "tianyan176"
# 云端仿真机（与真机同账号、同 API，便于“本地-云端-真机”三方对照）
MACHINE_FULL_AMP_SIM = "tianyan_sw"   # 全振幅量子仿真机（精确，小规模）
MACHINE_NOISY_SIM = "tianyan_tnn"     # 带噪声量子仿真机（模拟真机噪声）

# 天衍-176 物理指标（来自平台官方说明，用于误差分析）
TIANYAN176_SPEC = {
    "n_qubits": 66,
    "n_couplers": 110,
    "T1_us": 34.2,
    "T2_us": 3.09,
    "readout_error": 0.0598,
    "oneq_gate_error": 0.0018,
    "twoq_gate_error": 0.0192,
}


def load_api_key() -> str:
    """从当前工作目录的 apikey.txt 读取天衍平台密钥。"""
    if not APIKEY_FILE.exists():
        raise FileNotFoundError(f"未找到密钥文件：{APIKEY_FILE}")
    key = APIKEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("apikey.txt 内容为空")
    return key


def make_platform(machine: str = MACHINE_REAL, login: bool = True) -> TianYanPlatform:
    """创建并返回已选定量子计算机的 TianYanPlatform 实例。

    Args:
        machine: 量子计算机名称，如 tianyan176 / tianyan_sw / tianyan_tnn。
        login: 是否在构造时登录（query_quantum_computer_list 等只读操作需要登录态）。
    """
    key = load_api_key()
    platform = TianYanPlatform(login_key=key, machine_name=machine)
    if login and not getattr(platform, "is_login", False):
        platform.login()
    return platform


def get_machine_topology(platform: TianYanPlatform, machine: str = MACHINE_REAL):
    """下载真机拓扑与校准信息，返回 (可用比特列表, 耦合边列表, 完整config)。

    耦合边形如 [(0, 1), (1, 2), ...]，已剔除被禁用的比特/耦合。
    失败时返回 None，调用方可退回到默认连通链。
    """
    try:
        cfg = platform.download_config(machine=machine)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 下载 {machine} 拓扑失败：{exc}")
        return None

    disabled_q = set()
    if cfg.get("disabledQubits"):
        disabled_q = {int(q[1:]) for q in cfg["disabledQubits"].split(",") if q}
    disabled_c = set()
    if cfg.get("disabledCouplers"):
        disabled_c = {c for c in cfg["disabledCouplers"].split(",") if c}

    overview = cfg.get("overview", {})
    coupler_map = overview.get("coupler_map", {})
    edges = []
    for cname, pair in coupler_map.items():
        if cname in disabled_c:
            continue
        # pair 可能是 "Q0 Q1" / ["Q0","Q1"] / [0,1] 等格式，统一解析
        if isinstance(pair, str):
            nums = [int(x[1:]) for x in pair.replace(",", " ").split() if x.startswith("Q")]
        else:
            nums = [int(str(x)[1:]) if str(x).startswith("Q") else int(x) for x in pair]
        if len(nums) == 2 and all(n not in disabled_q for n in nums):
            edges.append(tuple(sorted(nums)))

    available = [int(q[1:]) for q in overview.get("qubits", [])
                 if int(q[1:]) not in disabled_q]
    return available, edges, cfg


def save_result(name: str, data) -> Path:
    """把实验结果以 JSON 落盘到 results/ 目录，返回文件路径。"""
    path = OUTPUT_DIR / f"{name}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
    return path


if __name__ == "__main__":
    # 自检：确认密钥、登录、机器列表、tianyan176 状态
    print("=== 配置自检 ===")
    print(f"密钥文件: {APIKEY_FILE}  ({'存在' if APIKEY_FILE.exists() else '缺失'})")
    p = make_platform(MACHINE_REAL)
    print("天衍-176 物理指标:", json.dumps(TIANYAN176_SPEC, ensure_ascii=False))
    print("\n可用量子计算机列表 (name, status, type):")
    for row in p.query_quantum_computer_list():
        # row 形如 [id, free/paid, running/calibration, name]
        print(f"  {row[-1]:<22} {row[1]:<6} {row[2]}")
    topo = get_machine_topology(p, MACHINE_REAL)
    if topo:
        avail, edges, _ = topo
        print(f"\ntianyan176 拓扑: 可用比特 {len(avail)} 个, 可用耦合 {len(edges)} 条")
    print("\n[OK] 本地与天衍量子云协同环境就绪。")
