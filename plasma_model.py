"""托卡马克等离子体平衡重建的物理模型与“问题映射”。

核心思路（对应实验一）：
  1. 把 Grad-Shafranov 方程的逆问题（由磁测量反推电流剖面）离散化；
  2. 电流剖面用 K 个基函数展开，系数取二值 {0,1}（某模是否激活）；
  3. 正问题  d = A·x  （A = -μ₀·M·L⁻¹·Φ 为响应矩阵）；
  4. 逆问题  min ||A·x - d||²  ⇒  QUBO  ⇒  Ising 哈密顿量 H = ΣhᵢZᵢ + ΣJᵢⱼZᵢZⱼ；
  5. 平衡重建 ⇔ 求 H 的基态（VQE 的目标）。

这样“聚变物理最耗时的平衡重建”就被映射成可在 NISQ 设备上用 VQE 求解的基态搜索问题。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# ── 1. Grad-Shafranov 正问题离散化 ───────────────────────────────────────
def grad_shafranov_operator(nr: int, a: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """构造一维径向 Grad-Shafranov 算子 L 与径向坐标 r。

    大环径比、圆截面近似下，极向磁通 ψ(r) 满足：
        (1/r) d/dr (r dψ/dr) = -μ₀ jφ(r)
    离散化后 L·ψ = -μ₀·j。边界条件 ψ(0)=ψ(a)=0（磁轴与等离子体边界）。
    返回的 L 为 (nr-2)×(nr-2) 的三对角矩阵（已剔除边界点）。
    """
    r = np.linspace(0.0, a, nr)
    dr = r[1] - r[0]
    ri = r[1:-1]                      # 内部点
    riph = 0.5 * (ri[:-1] + ri[1:])   # r_{i+1/2}
    # 内部点数
    n = nr - 2
    main = np.zeros(n)
    lower = np.zeros(n - 1)
    upper = np.zeros(n - 1)
    for i in range(n):
        rm = r[i] + 0.5 * dr if i == 0 else riph[i - 1]   # r_{i-1/2}
        rp = r[i + 2] - 0.5 * dr if i == n - 1 else riph[i]  # r_{i+1/2}
        main[i] = -(rm + rp) / (ri[i] * dr * dr)
        if i < n - 1:
            upper[i] = rp / (ri[i] * dr * dr)
            lower[i] = rm / (ri[i + 1] * dr * dr)
    L = np.diag(main) + np.diag(upper, 1) + np.diag(lower, -1)
    return L, r


def current_basis(r: np.ndarray, k: int, kind: str = "poly") -> np.ndarray:
    """电流剖面基函数 φₖ(r)。

    kind="poly": φₖ(r) = (1-(r/a)²)^(k+1)，峰化分布（原设定）。
    kind="box" : 径向 K 等分区间的分段常值（径向分区电流密度，标准离散化）。
    kind="hat" : 径向 K 等分节点上的分段线性帽函数。
    后两种基的支撑近似不相交，可显著降低响应矩阵的列共线性。
    """
    a = r[-1]
    rho = r / a
    if kind == "poly":
        return np.stack([(1.0 - rho ** 2) ** (kk + 1) for kk in range(k)], axis=1)
    edges = np.linspace(0.0, 1.0, k + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if kind == "box":
        cols = []
        for kk in range(k):
            col = ((rho >= edges[kk]) & (rho < edges[kk + 1])).astype(float)
            if kk == k - 1:
                col = ((rho >= edges[kk]) & (rho <= edges[kk + 1])).astype(float)
            cols.append(col)
        return np.stack(cols, axis=1)
    if kind == "hat":
        knots = np.concatenate(([0.0], centers, [1.0]))
        vals = np.concatenate(([0.0], np.ones(k), [0.0]))
        return np.stack([np.interp(rho, knots, vals * (np.arange(len(vals)) == kk + 1))
                         for kk in range(k)], axis=1)
    raise ValueError(f"未知基函数类型: {kind}")


def build_response_matrix(nr: int, k_modes: int, n_probes: int,
                          mu0: float = 1.0, a: float = 1.0,
                          seed: int | None = None,
                          basis: str = "poly") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构造响应矩阵 A（n_probes × K）及相关网格。

    A = -μ₀ · M · L⁻¹ · Φ，把“模态幅值 x”映射到“探针测量 d”。
    采用归一化单位（μ₀=1, a=1）并对 A 做幅值归一化，保证 QUBO 系数为 O(1) 量级、
    Ising 耦合非平凡，便于 VQE 与优化器求解；整体缩放不影响 argmin。
    """
    rng = np.random.default_rng(seed)
    L, r = grad_shafranov_operator(nr, a)
    Linv = np.linalg.inv(L)
    Phi = current_basis(r[1:-1], k_modes, kind=basis)   # (nr-2, K) 内部点上的基
    # 探针位置：均匀分布在内部径向区间（模拟磁探针）
    probe_idx = np.linspace(1, nr - 2, n_probes).round().astype(int)
    probe_idx = np.clip(probe_idx, 1, nr - 2) - 1     # 映射到内部点下标
    M = np.zeros((n_probes, nr - 2))
    M[np.arange(n_probes), probe_idx] = 1.0
    A = -mu0 * M @ Linv @ Phi
    # 幅值归一化（保留物理结构，仅改变整体尺度）
    scale = np.max(np.abs(A))
    if scale > 0:
        A = A / scale
    return A, r, Phi, probe_idx


# ── 2. 合成数据 ──────────────────────────────────────────────────────────
@dataclass
class SyntheticData:
    A: np.ndarray                 # 响应矩阵 (n_probes, K)
    x_true: np.ndarray            # 真实二值模态 (K,)
    d_clean: np.ndarray           # 无噪声测量
    d_noisy: np.ndarray           # 含噪声测量
    noise_level: float            # 相对噪声水平
    r: np.ndarray
    Phi: np.ndarray
    probe_idx: np.ndarray


def generate_synthetic_data(nr: int = 24, k_modes: int = 4, n_probes: int = 8,
                            noise_level: float = 0.02, seed: int = 42,
                            basis: str = "poly") -> SyntheticData:
    """生成一组合成平衡重建数据：随机选取激活模态 → 正问题求解 → 加噪声。"""
    A, r, Phi, probe_idx = build_response_matrix(nr, k_modes, n_probes,
                                                 seed=seed, basis=basis)
    rng = np.random.default_rng(seed + 1)
    # 真实解：随机激活约一半模态（保证基态非平凡）
    x_true = (rng.random(k_modes) < 0.5).astype(float)
    if x_true.sum() == 0:                      # 避免全 0
        x_true[rng.integers(k_modes)] = 1.0
    d_clean = A @ x_true
    sigma = noise_level * np.linalg.norm(d_clean) / max(np.sqrt(len(d_clean)), 1.0)
    d_noisy = d_clean + rng.normal(0.0, sigma, size=d_clean.shape)
    return SyntheticData(A, x_true, d_clean, d_noisy, noise_level, r, Phi, probe_idx)


# ── 3. QUBO → Ising 映射 ────────────────────────────────────────────────
def qubo_from_least_squares(A: np.ndarray, d: np.ndarray) -> np.ndarray:
    """由 min||A·x-d||² 构造对称 QUBO 矩阵 Q（线性项放在对角元）。"""
    AtA = A.T @ A
    Atd = A.T @ d
    Q = AtA.copy()
    np.fill_diagonal(Q, np.diag(AtA) - 2.0 * Atd)   # 对角 = 二次 + 线性
    return 0.5 * (Q + Q.T)                            # 数值上对称化


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QUBO(0/1) → Ising(+1/-1)：x=(1-z)/2。返回 (h, J)。

    H = Σ hᵢ zᵢ + Σ_{i<j} Jᵢⱼ zᵢzⱼ + const（常数项省略，不影响求基态）。
    """
    n = Q.shape[0]
    # 注意：先把对角项一次性赋给全部 h_i，再累加耦合成对项。
    # 否则在 i 循环中执行 h[j] -= ... 后，j 轮又会用 h[j] = -0.5*Q[j,j] 覆盖掉
    # 之前累加的项（曾导致哈密顿量错误、基态判错）。
    h = -0.5 * np.diag(Q).copy()
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            J[i, j] = 0.5 * Q[i, j]
            h[i] -= 0.25 * (Q[i, j] + Q[j, i])
            h[j] -= 0.25 * (Q[i, j] + Q[j, i])
    return h, J


def ising_hamiltonian_matrix(h: np.ndarray, J: np.ndarray) -> np.ndarray:
    """构造 Ising 哈密顿量的完整 2ⁿ×2ⁿ 矩阵（n≤14 时用于精确对角化/模拟器期望）。"""
    n = len(h)
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    # Z 作用在第 k 比特上的矩阵：Z_k
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    def kron_at(gate, k, n):
        ops = [I2] * n
        ops[k] = gate
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        return out

    for k in range(n):
        H += h[k] * kron_at(Z, k, n)
    for i in range(n):
        for j in range(i + 1, n):
            if J[i, j] != 0.0:
                H += J[i, j] * kron_at(Z, i, n) @ kron_at(Z, j, n)
    return H


def energy_of_bitstring(bits: np.ndarray, h: np.ndarray, J: np.ndarray) -> float:
    """计算某个二值态 x（0/1）对应的 Ising 能量。

    E = Σ hᵢzᵢ + Σ_{i<j} Jᵢⱼ zᵢzⱼ。注意 J 仅存上三角（J[i,j], i<j），故先用
    J+Jᵀ 对称化再做 zᵀ(J+Jᵀ)z = 2Σ_{i<j}Jᵢⱼzᵢzⱼ，取一半即得单次计数，
    与 ising_hamiltonian_matrix（只对 i<j 累加一次）保持一致。
    """
    z = 1.0 - 2.0 * bits                       # 0→+1, 1→-1
    return float(np.dot(h, z) + 0.5 * np.dot(z, (J + J.T) @ z))


# ── 4. 经典求解（实验一基准）────────────────────────────────────────────
@dataclass
class ClassicalResult:
    method: str
    x_opt: np.ndarray
    energy: float
    residual: float                          # ||A x - d||
    time_s: float
    history: list = field(default_factory=list)


def solve_classical_exact(h: np.ndarray, J: np.ndarray, A: np.ndarray,
                          d: np.ndarray) -> ClassicalResult:
    """暴力枚举 2ⁿ 个二值态（n 小时为精确全局最优，作为金标准）。"""
    n = len(h)
    t0 = time.perf_counter()
    best_x, best_e = None, np.inf
    for s in range(2 ** n):
        bits = np.array([(s >> k) & 1 for k in range(n)], dtype=float)
        e = energy_of_bitstring(bits, h, J)
        if e < best_e:
            best_e, best_x = e, bits.copy()
    dt = time.perf_counter() - t0
    return ClassicalResult("classical_exact", best_x, best_e,
                           float(np.linalg.norm(A @ best_x - d)), dt)


def solve_classical_gradient(A: np.ndarray, d: np.ndarray, h: np.ndarray, J: np.ndarray,
                             iters: int = 400, lr: float = 0.5,
                             restarts: int = 8, seed: int = 0) -> ClassicalResult:
    """连续松弛 + 梯度下降（代表经典数值优化器，记录收敛曲线）。

    采用多起点 + L-BFGS-B（箱约束 [0,1]）以避免陷入差的局部解，
    作为公平的经典基准。返回最优二值化解与其收敛曲线。
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    n = A.shape[1]
    AtA = A.T @ A
    Atd = A.T @ d

    def cost_and_grad(xx):
        res = A @ xx - d
        return float(res @ res), 2.0 * (AtA @ xx - Atd)

    t0 = time.perf_counter()
    history = []
    best_x, best_res = None, np.inf
    for _ in range(restarts):
        x0 = rng.uniform(0.0, 1.0, size=n)
        sol = minimize(cost_and_grad, x0, jac=True, method="L-BFGS-B",
                       bounds=[(0.0, 1.0)] * n, options={"maxiter": iters})
        if sol.fun < best_res:
            best_res, best_x = sol.fun, sol.x
            history.append(best_res)
    x_bin = (best_x > 0.5).astype(float)
    dt = time.perf_counter() - t0
    return ClassicalResult("classical_gradient", x_bin, energy_of_bitstring(x_bin, h, J),
                           float(np.linalg.norm(A @ x_bin - d)), dt, history)


def reconstructed_profile(x: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """由模态幅值 x 重建径向极向磁通剖面对应的电流密度 j(r)。"""
    return Phi @ x


if __name__ == "__main__":
    # 快速自检：生成数据 → 建哈密顿量 → 经典求解
    data = generate_synthetic_data(noise_level=0.02)
    print(f"真实模态 x_true = {data.x_true.astype(int)}")
    Q = qubo_from_least_squares(data.A, data.d_noisy)
    h, J = qubo_to_ising(Q)
    print(f"Ising: n={len(h)} 比特, h={np.round(h,4)}, 非零 J 对={int((np.abs(J)>1e-9).sum()//2)}")
    # 一致性自检：对全部 2ⁿ 个态，Ising 能量与 QUBO 目标必须只差一个常数
    const_h = (0.5 * np.trace(Q) + 0.25 * np.sum(np.triu(Q + Q.T, 1)))
    max_dev = 0.0
    n = len(h)
    for s in range(2 ** n):
        bits = np.array([(s >> k) & 1 for k in range(n)], dtype=float)
        f_qubo = float(bits @ Q @ bits)   # 对称 QUBO 目标 xᵀQx
        max_dev = max(max_dev, abs(energy_of_bitstring(bits, h, J) + const_h - f_qubo))
    assert max_dev < 1e-9, f"QUBO/Ising 映射不一致：最大偏差 {max_dev:.3e}"
    print(f"[自检] QUBO↔Ising 一致性：最大偏差 {max_dev:.2e}（应为 0 量级）")
    ex = solve_classical_exact(h, J, data.A, data.d_noisy)
    gd = solve_classical_gradient(data.A, data.d_noisy, h, J)
    print(f"精确枚举: x={ex.x_opt.astype(int)} E={ex.energy:.4e} 残差={ex.residual:.4e} 用时={ex.time_s*1e3:.2f}ms")
    print(f"梯度下降: x={gd.x_opt.astype(int)} E={gd.energy:.4e} 残差={gd.residual:.4e} 用时={gd.time_s*1e3:.2f}ms")
    print(f"与真值匹配(精确): {int((ex.x_opt==data.x_true).sum())}/{len(data.x_true)} 比特正确")
