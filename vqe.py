"""变分量子本征求解器 (VQE) —— 实验二/三/四的核心算法实现。

关键观察（决定整个 VQE 设计）：
  本课题由平衡重建导出的 Ising 哈密顿量
      H = Σ hᵢ Zᵢ + Σ_{i<j} Jᵢⱼ Zᵢ Zⱼ
  只含 Z 与 ZZ 项，对角化于计算基。这意味着：
    1. 基态本身就是某个计算基态（一串 0/1），不是叠加态；
    2. 所有期望值都可在 Z 基（量子硬件原生测量基）下直接读出，
       无需做任何基变换 —— 每次 VQE 迭代只提交 1 条电路；
    3. ⟨Zᵢ⟩ = P(sᵢ=0) − P(sᵢ=1)，⟨ZᵢZⱼ⟩ = Σ_s (−1)^(sᵢ+sⱼ) P(s)。

Ansatz 选型：
  采用硬件高效 Ry-CZ ansatz（HEA 变体），每层 = 全局 Ry + 线性链 CZ。
  - Ry 单比特门可在 Bloch 球 Y-Z 平面旋转，足以单独制备 |0⟩/|1⟩ 计算基；
  - CZ 与天衍-176 原生两比特门一致，避免额外分解；
  - 参数数 = (depth+1) × n，n=4、depth=2 时仅 12 个参数，VQE 易收敛。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize

from cqlib import Circuit, Parameter
from cqlib.simulator import StatevectorSimulator


# ── 1. Ansatz 设计 ──────────────────────────────────────────────────────
def make_ansatz(n_qubits: int, depth: int = 2,
                qubit_indices: Optional[list[int]] = None) -> tuple[Circuit, list[Parameter]]:
    """构造硬件高效 Ry-CZ ansatz 模板电路。

    结构（depth 层重复）：
        L0: Ry(θ) on each qubit                      # 初始参数化层
        Lk: CZ on chain (Q0-Q1, Q1-Q2, ...)          # 线性链纠缠
            Ry(θ) on each qubit                      # 参数化层
    返回 (未赋参电路, 参数列表)。共 (depth+1)*n_qubits 个参数。

    设计要点：
      - 用线性链 CZ 而非全连接，深度最浅，与 tianyan176 物理拓扑友好；
      - 不用 RZ，因为 Ising 基态为计算基态，Y-Z 平面自由度已足够；
      - 不加 H 初始化（默认 |0...0⟩ 即可，Ry 已能覆盖整个 Y-Z 大圆）。

    Args:
      qubit_indices: 物理比特下标列表（如 [0, 6, 12, 18]），用于真机提交。
                     若为 None，则用逻辑比特 [0, 1, ..., n-1]（模拟器用）。
                     列表顺序即线性链顺序：CZ 作用在 (q[0],q[1]), (q[1],q[2]), ...
                     测量结果的 bitstring 中，bit i 对应 qubit_indices[i]。
    """
    if qubit_indices is None:
        qubit_indices = list(range(n_qubits))
    if len(qubit_indices) != n_qubits:
        raise ValueError(f"qubit_indices 长度 {len(qubit_indices)} != n_qubits {n_qubits}")
    params = [Parameter(f"th_{l}_{q}") for l in range(depth + 1) for q in range(n_qubits)]
    c = Circuit(qubit_indices, parameters=params)
    # 第 0 层：每个比特上 Ry
    for i, q in enumerate(qubit_indices):
        c.ry(q, params[i])
    # depth 个 (纠缠 + Ry) 块
    for l in range(1, depth + 1):
        for i in range(n_qubits - 1):
            c.cz(qubit_indices[i], qubit_indices[i + 1])
        for i, q in enumerate(qubit_indices):
            c.ry(q, params[l * n_qubits + i])
    c.measure_all()
    return c, params


def assign_params(ansatz: Circuit, params: list[Parameter], values: np.ndarray) -> Circuit:
    """把数值绑定到 ansatz 模板上，返回可用于运行的新电路。"""
    values = np.asarray(values, dtype=float)
    bind = {p: float(v) for p, v in zip(params, values)}
    return ansatz.assign_parameters(bind, inplace=False)


def build_ansatz_with_values(n_qubits: int, depth: int, values: np.ndarray,
                             cz_scale: int = 1,
                             qubit_indices: Optional[list[int]] = None) -> Circuit:
    """直接按结构构造已赋参的 Ry-CZ ansatz，可选 CZ 倍增（用于 ZNE）。

    cz_scale=1 → 标准电路；cz_scale=k → 每条 CZ 重复 k 次（CZ·CZ=I 但噪声放大 ~k 倍）。
    比从模板复制再解析更稳健，避免 Parameter 处理上的边界情况。

    Args:
      qubit_indices: 物理比特下标列表，用于真机提交。None → 逻辑 [0..n-1]。
    """
    if qubit_indices is None:
        qubit_indices = list(range(n_qubits))
    if len(qubit_indices) != n_qubits:
        raise ValueError(f"qubit_indices 长度 {len(qubit_indices)} != n_qubits {n_qubits}")
    values = np.asarray(values, dtype=float)
    n_params = (depth + 1) * n_qubits
    if len(values) != n_params:
        raise ValueError(f"参数数不匹配：期望 {n_params}，实际 {len(values)}")
    c = Circuit(qubit_indices)
    # 第 0 层 Ry
    for i, q in enumerate(qubit_indices):
        c.ry(q, float(values[i]))
    # depth 个 (CZ × cz_scale + Ry) 块
    for l in range(1, depth + 1):
        for i in range(n_qubits - 1):
            for _ in range(cz_scale):
                c.cz(qubit_indices[i], qubit_indices[i + 1])
        for i, q in enumerate(qubit_indices):
            c.ry(q, float(values[l * n_qubits + i]))
    c.measure_all()
    return c


# ── 1.5 读出误差缓解 ────────────────────────────────────────────────────
def load_readout_errors(platform, machine: str,
                        qubit_indices: list[int]) -> Optional[list[float]]:
    """从 download_config 中提取指定物理比特的读出误差（概率，0~0.5）。

    天衍平台的读出误差存放于 cfg["readout"]["readoutArray"]["Readout Error"]，
    其中 param_list 为百分数（如 3.54 表示 3.54%），qubit_used 为对应 Q 名。
    """
    try:
        cfg = platform.download_config(machine=machine)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] download_config 失败：{exc}")
        return None
    try:
        ro = cfg["readout"]["readoutArray"]["Readout Error"]
        params = ro["param_list"]            # 百分数列表
        qnames = ro["qubit_used"]            # ["Q0", "Q6", ...]
    except (KeyError, TypeError):
        return None
    # 构建 {qubit_idx: error_prob} 字典
    err_map: dict[int, float] = {}
    for name, val in zip(qnames, params):
        try:
            idx = int(name[1:])                          # "Q6" → 6
            err_map[idx] = float(val) / 100.0            # 3.54 → 0.0354
        except (ValueError, TypeError):
            continue
    # 取链上 n 个比特的读出误差
    return [err_map.get(q, 0.0) for q in qubit_indices]


def mitigate_readout_independent(counts: dict[str, int],
                                 readout_err: Optional[list[float]],
                                 n: int) -> dict[str, int]:
    """独立比特读出误差缓解（矩阵反演法）。

    模型：每个比特 i 的读出误差为 e_i，即
        P(obs=b | true=b) = 1-e_i,   P(obs=b | true=1-b) = e_i。
    联合响应矩阵 R = R_{n-1} ⊗ ... ⊗ R_0（Kronecker 积，n≤10 时 2^n×2^n 可承受）。
    校正：P_true = R⁻¹ · P_obs，再裁剪到 [0,∞) 并重新归一化。

    bitstring 约定：左字符=qubit n-1, 右字符=qubit 0（与 cqlib 一致），
    故 int(s,2) 的 bit i = qubit i，与 Kronecker 顺序（bit 0 = LSB = qubit 0）匹配。
    """
    if not readout_err or len(readout_err) < n:
        return counts
    total = sum(counts.values())
    if total == 0:
        return counts

    # 构造 P_obs 向量（按整数索引，bit 0 = qubit 0 = LSB）
    p_obs = np.zeros(2 ** n)
    for s, c in counts.items():
        if len(s) != n:
            continue
        p_obs[int(s, 2)] = c / total

    # 构造联合响应矩阵 R（R_{n-1} ⊗ ... ⊗ R_0，使 bit i ↔ qubit i）
    R = np.array([[1.0]])
    for i in range(n - 1, -1, -1):
        e = float(readout_err[i]) if i < len(readout_err) else 0.0
        e = min(max(e, 0.0), 0.499)              # 防 e≥0.5 使矩阵奇异
        R_i = np.array([[1 - e, e], [e, 1 - e]])
        R = np.kron(R, R_i)

    # 求解 R · P_true = P_obs
    try:
        p_true = np.linalg.solve(R, p_obs)
    except np.linalg.LinAlgError:
        return counts
    p_true = np.clip(p_true, 0.0, None)
    s_total = p_true.sum()
    if s_total <= 0:
        return counts
    p_true /= s_total

    new_counts = {}
    for idx in range(2 ** n):
        if p_true[idx] > 0:
            s = format(idx, f"0{n}b")
            new_counts[s] = int(round(p_true[idx] * total))
    return new_counts


# ── 2. 从测量结果计算 Ising 能量 ────────────────────────────────────────
def _z_value(bitstring: str, qubit: int) -> int:
    """从 bitstring 中取第 qubit 的 Z 值：'0'→+1, '1'→−1。

    bitstring 约定（cqlib StatevectorSimulator / 真机原始结果一致）：
        最左字符 = 最高位 qubit (n-1)，最右字符 = qubit 0。
    所以 qubit i 对应字符 s[n-1-i] = s[-1-i]。
    """
    char = bitstring[-1 - qubit]
    return +1 if char == "0" else -1


def expectation_from_probs(probs: dict[str, float], h: np.ndarray, J: np.ndarray) -> float:
    """由概率分布 {bitstring: prob} 计算 ⟨H⟩ = Σhᵢ⟨Zᵢ⟩ + Σ_{i<j}Jᵢⱼ⟨ZᵢZⱼ⟩。

    适用于：StatevectorSimulator.probs()、SimpleSimulator.probs()。
    """
    n = len(h)
    z_exp = np.zeros(n)
    zz_exp = np.zeros((n, n))
    for s, p in probs.items():
        if p == 0.0:
            continue
        z = np.array([_z_value(s, i) for i in range(n)], dtype=float)
        z_exp += z * p
        # 外积后只取上三角
        zz = np.outer(z, z)
        for i in range(n):
            for j in range(i + 1, n):
                zz_exp[i, j] += zz[i, j] * p
    energy = float(np.dot(h, z_exp))
    for i in range(n):
        for j in range(i + 1, n):
            energy += J[i, j] * zz_exp[i, j]
    return energy


def expectation_from_counts(counts: dict[str, int], h: np.ndarray, J: np.ndarray) -> float:
    """由原始计数 {bitstring: count} 计算 ⟨H⟩（自动归一化）。"""
    total = sum(counts.values())
    if total == 0:
        return float("inf")
    probs = {s: c / total for s, c in counts.items()}
    return expectation_from_probs(probs, h, J)


def top_bitstring(probs_or_counts: dict) -> str:
    """返回概率/计数最高的 bitstring（VQE 的离散化输出）。"""
    return max(probs_or_counts.items(), key=lambda kv: kv[1])[0]


def bitstring_to_x(s: str) -> np.ndarray:
    """bitstring → 二值模态向量 x（'0'→0, '1'→1），与 plasma_model 一致。"""
    n = len(s)
    # s[-1-i] = qubit i，所以 x[i] = int(s[-1-i])
    return np.array([int(s[-1 - i]) for i in range(n)], dtype=float)


# ── 3. VQE 结果数据结构 ────────────────────────────────────────────────
@dataclass
class VQEResult:
    method: str                          # 'simulator' / 'real_hardware' / 'real_hardware_zne'
    n_qubits: int
    depth: int
    optimal_params: np.ndarray
    optimal_energy: float
    optimal_bitstring: str
    optimal_x: np.ndarray                # 二值模态向量
    residual: Optional[float] = None     # ||A x - d||，由外层填入
    time_s: float = 0.0
    n_circuit_evals: int = 0             # 总电路执行次数
    energy_history: list = field(default_factory=list)
    params_history: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


# ── 4. 实验二：本地模拟器 VQE ──────────────────────────────────────────
def vqe_simulator(h: np.ndarray, J: np.ndarray, A: np.ndarray, d: np.ndarray,
                  depth: int = 2, max_iter: int = 200, seed: int = 0,
                  method: str = "COBYLA", verbose: bool = True) -> VQEResult:
    """在本地 StatevectorSimulator 上跑 VQE。

    StatevectorSimulator 是 C 后端精确模拟器，无采样噪声，便于：
      - 验证 ansatz 表达能力（能否到精确基态）；
      - 为真机 VQE 提供良好初值；
      - 与经典精确解做“金标准”对照。

    每次迭代：构造电路 → 模拟 → probs() → 算 ⟨H⟩ → 优化器更新参数。
    """
    n = len(h)
    ansatz, params = make_ansatz(n, depth)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, size=len(params))

    eval_count = {"n": 0}
    history = []

    def cost(theta):
        eval_count["n"] += 1
        c = assign_params(ansatz, params, theta)
        sim = StatevectorSimulator(c)
        probs = sim.probs()
        e = expectation_from_probs(probs, h, J)
        history.append(e)
        return e

    t0 = time.perf_counter()
    res = minimize(cost, x0, method=method,
                   options={"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-6}
                   if method == "COBYLA" else {"maxiter": max_iter})
    dt = time.perf_counter() - t0

    # 用最优参数重新跑一次，取最终分布
    c_opt = assign_params(ansatz, params, res.x)
    sim_opt = StatevectorSimulator(c_opt)
    probs_opt = sim_opt.probs()
    bs = top_bitstring(probs_opt)
    x_opt = bitstring_to_x(bs)
    final_e = expectation_from_probs(probs_opt, h, J)

    if verbose:
        print(f"[VQE-sim] 收敛：E={final_e:.4e}  evals={eval_count['n']}  "
              f"用时={dt:.2f}s  bitstring={bs}")
    return VQEResult(
        method="simulator", n_qubits=n, depth=depth,
        optimal_params=res.x, optimal_energy=final_e,
        optimal_bitstring=bs, optimal_x=x_opt,
        residual=float(np.linalg.norm(A @ x_opt - d)),
        time_s=dt, n_circuit_evals=eval_count["n"],
        energy_history=history, params_history=[],
    )


# ── 5. 实验三：tianyan176 真机 VQE + 误差缓解 ──────────────────────────
def _submit_and_get_counts(platform, qcis: str, shots: int, machine: str,
                           max_wait: int = 3600,
                           max_submit_retries: int = 12,
                           retry_sleep_s: int = 60) -> dict[str, int]:
    """提交一条 QCIS 电路到天衍真机，阻塞等待结果，返回 {bitstring: count}。

    通过 LaboratoryUtils 把真机原始 resultStatus 转成 bitstring 计数字典。

    含提交重试：天衍真机会周期性进入"校准中"状态（submit 抛 CqlibRequestError），
    通常几分钟后恢复。本函数在遇到校准错误时按 retry_sleep_s 间隔重试，
    最多 max_submit_retries 次（默认 12 次 × 60s = 12 分钟），扛过一次校准周期。
    """
    import time as _time
    from cqlib.utils.laboratory_utils import LaboratoryUtils
    from cqlib.exceptions import CqlibRequestError
    lab = LaboratoryUtils()

    last_err = None
    for attempt in range(1, max_submit_retries + 1):
        try:
            qids = platform.submit_experiment(
                circuit=qcis, num_shots=shots, machine_name=machine,
                is_verify=True,
            )
            break
        except CqlibRequestError as exc:
            last_err = exc
            msg = str(exc)
            # 校准中 / 暂时不可用 → 等待重试
            if ("校准" in msg or "Calibrat" in msg or "unavailable" in msg.lower()
                    or "暂时不可用" in msg):
                print(f"  [retry {attempt}/{max_submit_retries}] 真机校准中，"
                      f"等待 {retry_sleep_s}s 后重试 ...")
                _time.sleep(retry_sleep_s)
                continue
            raise
    else:
        raise RuntimeError(f"真机提交重试 {max_submit_retries} 次仍失败：{last_err}")

    if isinstance(qids, str):
        qids = [qids]
    results = platform.query_experiment(qids, max_wait_time=max_wait, sleep_time=5)
    if not results:
        raise RuntimeError("真机未返回结果")
    r = results[0]
    probs = lab.readout_data_to_state_probabilities_part(r)
    # probs 是 {bitstring: probability}；转成整数计数
    return {s: int(round(p * shots)) for s, p in probs.items()}


def vqe_real_hardware(platform, h: np.ndarray, J: np.ndarray, A: np.ndarray, d: np.ndarray,
                      machine: str, qubit_indices: list[int],
                      depth: int = 2, shots: int = 10000,
                      max_iter: int = 30, init_params: Optional[np.ndarray] = None,
                      seed: int = 0, method: str = "COBYLA",
                      readout_mitigate: bool = True,
                      verbose: bool = True) -> VQEResult:
    """在 tianyan176 真机上跑 VQE。

    与模拟器 VQE 的差异：
      1. 每次 cost 评估 = 1 次真机提交（含排队/执行时间，~30-60s/次）；
      2. 测量结果有统计涨落（shots 有限）和硬件噪声；
      3. 故 max_iter 设小（默认 30），并优先用模拟器最优参数作初值；
      4. 可选 readout_mitigate：用 download_config 的读出误差做简单校正。

    Args:
      qubit_indices: 物理比特下标列表（必须已在 tianyan176 拓扑上构成线性链）。
                     bitstring 中 bit i 对应 qubit_indices[i]，与 Ising 逻辑比特 i 对齐。

    返回的 VQEResult.extra 中包含排队时间、执行时间等真机专属信息。
    """
    n = len(h)
    if len(qubit_indices) != n:
        raise ValueError(f"qubit_indices 长度 {len(qubit_indices)} != n_qubits {n}")
    ansatz, params = make_ansatz(n, depth, qubit_indices=qubit_indices)
    rng = np.random.default_rng(seed)
    if init_params is None:
        x0 = rng.uniform(-np.pi, np.pi, size=len(params))
    else:
        x0 = np.array(init_params, dtype=float)

    # 读出误差（用于读出缓解）—— 仅取链上 n 个比特的读出误差
    readout_err = None
    if readout_mitigate:
        readout_err = load_readout_errors(platform, machine, qubit_indices)
        if verbose and readout_err:
            print(f"[VQE-real] 启用读出误差缓解，链上比特读出误差="
                  f"{np.round(readout_err, 4)} (平均={np.mean(readout_err):.4f})")

    def mitigate_counts(counts: dict[str, int]) -> dict[str, int]:
        """读出误差缓解（独立比特假设 + Kronecker 反演）。"""
        return mitigate_readout_independent(counts, readout_err, n)

    eval_count = {"n": 0}
    history = []
    timings = []

    def cost(theta):
        eval_count["n"] += 1
        c = assign_params(ansatz, params, theta)
        qcis = c.qcis
        t_submit = time.perf_counter()
        counts = _submit_and_get_counts(platform, qcis, shots, machine)
        dt = time.perf_counter() - t_submit
        timings.append(dt)
        if readout_mitigate and readout_err:
            counts = mitigate_counts(counts)
        e = expectation_from_counts(counts, h, J)
        history.append(e)
        if verbose:
            print(f"  [iter {eval_count['n']}] E={e:.4e}  wall={dt:.1f}s  "
                  f"top={top_bitstring(counts)}")
        return e

    t0 = time.perf_counter()
    res = minimize(cost, x0, method=method,
                   options={"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-3})
    dt_total = time.perf_counter() - t0

    # 用最优参数重新跑一次拿最终分布
    c_opt = assign_params(ansatz, params, res.x)
    counts_opt = _submit_and_get_counts(platform, c_opt.qcis, shots, machine)
    if readout_mitigate and readout_err:
        counts_opt = mitigate_counts(counts_opt)
    bs = top_bitstring(counts_opt)
    x_opt = bitstring_to_x(bs)
    final_e = expectation_from_counts(counts_opt, h, J)

    if verbose:
        print(f"[VQE-real] 收敛：E={final_e:.4e}  evals={eval_count['n']}  "
              f"总用时={dt_total:.1f}s  bitstring={bs}")
    return VQEResult(
        method="real_hardware", n_qubits=n, depth=depth,
        optimal_params=res.x, optimal_energy=final_e,
        optimal_bitstring=bs, optimal_x=x_opt,
        residual=float(np.linalg.norm(A @ x_opt - d)),
        time_s=dt_total, n_circuit_evals=eval_count["n"],
        energy_history=history,
        extra={"machine": machine, "shots": shots,
               "qubit_indices": list(qubit_indices),
               "per_eval_times_s": timings,
               "queue_plus_compute_s": dt_total,
               "readout_mitigated": bool(readout_mitigate and readout_err)},
    )


# ── 6. 误差缓解：零噪声外推 (ZNE) ─────────────────────────────────────
def richardson_extrapolate(energies: list[float], scales: list[int]) -> float:
    """Richardson 外推到零噪声 (λ=0)。

    给定在不同噪声尺度 λ₁,λ₂,...,λk 下的能量 E(λ₁),...,E(λk)，
    用 (k-1) 阶多项式拟合 E(λ) 并外推到 λ=0。
    """
    scales_arr = np.array(scales, dtype=float)
    energies_arr = np.array(energies, dtype=float)
    # 多项式拟合：E(λ) = a₀ + a₁λ + a₂λ² + ...；返回 a₀ = E(0)
    coeffs = np.polyfit(scales_arr, energies_arr, deg=len(scales) - 1)
    return float(coeffs[-1])  # 末位系数 = 常数项 = E(0)


def vqe_real_hardware_zne(platform, h: np.ndarray, J: np.ndarray, A: np.ndarray, d: np.ndarray,
                          machine: str, qubit_indices: list[int],
                          optimal_params: np.ndarray, depth: int = 2,
                          shots: int = 10000, zne_scales: tuple[int, ...] = (1, 2, 3),
                          readout_mitigate: bool = True,
                          verbose: bool = True) -> VQEResult:
    """在已收敛的最优参数下，做 ZNE 误差缓解。

    流程：
      1. 对每个噪声尺度 λ ∈ zne_scales，用 build_ansatz_with_values(cz_scale=λ)
         构造折叠电路（每条 CZ 重复 λ 次，CZ·CZ=I 但噪声放大 ~λ 倍）；
      2. 提交到真机，得到 counts，可选读出缓解，计算 ⟨H⟩_λ；
      3. Richardson 外推到 λ=0，得到零噪声能量。

    与 vqe_real_hardware 的区别：本函数不重新优化，只对一组参数做 ZNE，
    因此适合在主 VQE 收敛后做后处理。

    Args:
      qubit_indices: 物理比特下标列表（必须已在 tianyan176 拓扑上构成线性链）。
    """
    n = len(h)
    if len(qubit_indices) != n:
        raise ValueError(f"qubit_indices 长度 {len(qubit_indices)} != n_qubits {n}")

    # 读出误差（用于读出缓解）—— 仅取链上 n 个比特的读出误差
    readout_err = None
    if readout_mitigate:
        readout_err = load_readout_errors(platform, machine, qubit_indices)
        if verbose and readout_err:
            print(f"[VQE-ZNE] 启用读出误差缓解，链上比特读出误差="
                  f"{np.round(readout_err, 4)} (平均={np.mean(readout_err):.4f})")

    energies = []
    per_scale_counts = []
    t0 = time.perf_counter()
    for lam in zne_scales:
        c = build_ansatz_with_values(n, depth, optimal_params,
                                      cz_scale=lam, qubit_indices=qubit_indices)
        counts = _submit_and_get_counts(platform, c.qcis, shots, machine)
        if readout_mitigate and readout_err:
            counts = mitigate_readout_independent(counts, readout_err, n)
        e = expectation_from_counts(counts, h, J)
        energies.append(e)
        per_scale_counts.append(dict(counts))
        if verbose:
            print(f"  [ZNE λ={lam}] E={e:.4e}  top={top_bitstring(counts)}")
    dt = time.perf_counter() - t0

    e_zero = richardson_extrapolate(energies, list(zne_scales))
    # 取 λ=1 的 bitstring 作为最终输出（外推只对能量，bitstring 不可线性外推）
    bs = top_bitstring(per_scale_counts[0])
    x_opt = bitstring_to_x(bs)
    if verbose:
        print(f"[VQE-ZNE] 零噪声外推能量 E(λ=0)={e_zero:.4e}  "
              f"原 λ=1 能量={energies[0]:.4e}  总用时={dt:.1f}s")
    return VQEResult(
        method="real_hardware_zne", n_qubits=n, depth=depth,
        optimal_params=optimal_params, optimal_energy=e_zero,
        optimal_bitstring=bs, optimal_x=x_opt,
        residual=float(np.linalg.norm(A @ x_opt - d)),
        time_s=dt, n_circuit_evals=len(zne_scales),
        energy_history=energies,
        extra={"machine": machine, "shots": shots,
               "qubit_indices": list(qubit_indices),
               "zne_scales": list(zne_scales),
               "zne_energies": energies,
               "lambda1_energy": energies[0],
               "zero_noise_energy": e_zero,
               "per_scale_counts": per_scale_counts,
               "readout_mitigated": bool(readout_mitigate and readout_err)},
    )


if __name__ == "__main__":
    # 自检：在本地模拟器上验证 VQE 能找到 Ising 基态
    from plasma_model import (generate_synthetic_data, qubo_from_least_squares,
                              qubo_to_ising, solve_classical_exact, energy_of_bitstring)

    data = generate_synthetic_data(noise_level=0.02)
    Q = qubo_from_least_squares(data.A, data.d_noisy)
    h, J = qubo_to_ising(Q)
    print(f"Ising: n={len(h)} 比特")

    # 经典精确解
    ex = solve_classical_exact(h, J, data.A, data.d_noisy)
    print(f"经典精确: x={ex.x_opt.astype(int)} E={ex.energy:.4e}")

    # VQE 模拟器
    res = vqe_simulator(h, J, data.A, data.d_noisy, depth=2, max_iter=200)
    print(f"VQE 模拟器: x={res.optimal_x.astype(int)} E={res.optimal_energy:.4e}")
    print(f"与经典精确解一致: {np.array_equal(res.optimal_x, ex.x_opt)}")
