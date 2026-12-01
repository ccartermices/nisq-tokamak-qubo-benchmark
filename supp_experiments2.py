"""期刊论文补充实验：优化器对比、shot噪声分析、多实例统计。

三个实验均在本地 StatevectorSimulator 上执行（无需真机），
用于增加期刊论文的算法工程深度。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from cqlib import Circuit, Parameter
from cqlib.simulator import StatevectorSimulator

from plasma_model import (
    generate_synthetic_data, qubo_from_least_squares, qubo_to_ising,
    solve_classical_exact, solve_classical_gradient, energy_of_bitstring,
)
from vqe import (make_ansatz, assign_params, expectation_from_probs,
                 top_bitstring, bitstring_to_x, expectation_from_counts)

import config


def _build_simple_sampler(n_qubits, depth, h, J, shots, seed=0):
    """构造一个基于采样的 VQE cost 函数（用于 shot 噪声实验）。

    与 StatevectorSimulator.probs() 不同，这里用 sample() 引入有限 shots 统计涨落。
    """
    ansatz, params = make_ansatz(n_qubits, depth)
    rng = np.random.default_rng(seed)

    def cost(theta):
        c = assign_params(ansatz, params, theta)
        sim = StatevectorSimulator(c)
        # 用概率分布做多项式采样，模拟有限 shots
        probs = sim.probs()
        # 多项式采样
        items = list(probs.items())
        p = np.array([v for _, v in items])
        bs_list = [k for k, _ in items]
        idx = rng.choice(len(items), size=shots, p=p)
        counts = Counter([bs_list[i] for i in idx])
        e = expectation_from_counts(dict(counts), h, J)
        return e

    return ansatz, params, cost


# ── 实验 A：优化器对比 ─────────────────────────────────────────────────
def expA_optimizer_comparison(data, h, J, depth=2, max_iter=200, seed=0):
    """对比 COBYLA / Nelder-Mead / L-BFGS-B / SPSA 四种优化器。"""
    n = len(h)
    ansatz, params = make_ansatz(n, depth)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, size=len(params))

    optimizers = {
        "COBYLA": {"method": "COBYLA", "options": {"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-6}},
        "Nelder-Mead": {"method": "Nelder-Mead", "options": {"maxiter": max_iter, "xatol": 1e-6, "fatol": 1e-6}},
        "L-BFGS-B": {"method": "L-BFGS-B", "options": {"maxiter": max_iter, "eps": 1e-4}},
        "Powell": {"method": "Powell", "options": {"maxiter": max_iter, "ftol": 1e-6}},
    }

    # 经典精确解作基准
    ex = solve_classical_exact(h, J, data.A, data.d_noisy)
    e_exact = ex.energy

    results = {}
    for name, opt in optimizers.items():
        eval_count = {"n": 0}
        history = []

        def cost(theta, _h=h, _J=J):
            eval_count["n"] += 1
            c = assign_params(ansatz, params, theta)
            sim = StatevectorSimulator(c)
            probs = sim.probs()
            e = expectation_from_probs(probs, _h, _J)
            history.append(e)
            return e

        t0 = time.perf_counter()
        try:
            if opt["method"] == "L-BFGS-B":
                # L-BFGS-B 需要数值梯度
                res = minimize(cost, x0, method=opt["method"],
                               options=opt["options"])
            else:
                res = minimize(cost, x0, method=opt["method"],
                               options=opt["options"])
            dt = time.perf_counter() - t0

            c_opt = assign_params(ansatz, params, res.x)
            sim_opt = StatevectorSimulator(c_opt)
            probs_opt = sim_opt.probs()
            bs = top_bitstring(probs_opt)
            final_e = expectation_from_probs(probs_opt, h, J)
            x_opt = bitstring_to_x(bs)
            match = int(np.sum(x_opt == ex.x_opt))

            results[name] = {
                "final_energy": float(final_e),
                "energy_error": float(abs(final_e - e_exact)),
                "n_evals": eval_count["n"],
                "time_s": float(dt),
                "bitstring": bs,
                "modes_correct": match,
                "n_modes": n,
                "converged": bool(final_e < e_exact + 0.1),
                "energy_history": history,
            }
            print(f"  [{name}] E={final_e:.4e}  evals={eval_count['n']}  "
                  f"time={dt:.2f}s  match={match}/{n}  bs={bs}")
        except Exception as exc:
            dt = time.perf_counter() - t0
            results[name] = {"error": str(exc), "time_s": float(dt)}
            print(f"  [{name}] FAILED: {exc}")

    return {
        "experiment": "A_optimizer_comparison",
        "e_exact": float(e_exact),
        "x_exact": ex.x_opt.astype(int).tolist(),
        "depth": depth,
        "max_iter": max_iter,
        "results": results,
    }


# ── 实验 B：shot 噪声可扩展性分析 ───────────────────────────────────────
def expB_shot_noise_analysis(data, h, J, depth=2, max_iter=150, seed=0):
    """不同 shots 下 VQE 的收敛与精度。

    shots: 100, 500, 1000, 5000, 10000, 以及 statevector（无限）
    """
    n = len(h)
    ex = solve_classical_exact(h, J, data.A, data.d_noisy)
    e_exact = ex.energy

    shot_levels = [100, 500, 1000, 5000, 10000]
    results = {}

    # statevector 基准（无限 shots）
    ansatz, params = make_ansatz(n, depth)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, size=len(params))

    eval_count = {"n": 0}
    history_sv = []

    def cost_sv(theta):
        eval_count["n"] += 1
        c = assign_params(ansatz, params, theta)
        sim = StatevectorSimulator(c)
        probs = sim.probs()
        e = expectation_from_probs(probs, h, J)
        history_sv.append(e)
        return e

    t0 = time.perf_counter()
    res_sv = minimize(cost_sv, x0, method="COBYLA",
                      options={"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-6})
    dt_sv = time.perf_counter() - t0
    c_opt = assign_params(ansatz, params, res_sv.x)
    sim_opt = StatevectorSimulator(c_opt)
    probs_opt = sim_opt.probs()
    bs_sv = top_bitstring(probs_opt)
    e_sv = expectation_from_probs(probs_opt, h, J)
    results["statevector"] = {
        "final_energy": float(e_sv),
        "energy_error": float(abs(e_sv - e_exact)),
        "n_evals": eval_count["n"],
        "time_s": float(dt_sv),
        "bitstring": bs_sv,
        "modes_correct": int(np.sum(bitstring_to_x(bs_sv) == ex.x_opt)),
        "energy_history": history_sv,
    }
    print(f"  [statevector] E={e_sv:.4e}  evals={eval_count['n']}  time={dt_sv:.2f}s")

    # 不同 shots 的采样 VQE
    for shots in shot_levels:
        ansatz_s, params_s, cost_s = _build_simple_sampler(n, depth, h, J, shots, seed=seed)
        eval_count_s = {"n": 0}
        history_s = []

        def cost_shot(theta, _cost=cost_s):
            eval_count_s["n"] += 1
            e = _cost(theta)
            history_s.append(e)
            return e

        t0 = time.perf_counter()
        try:
            res = minimize(cost_shot, x0, method="COBYLA",
                          options={"maxiter": max_iter, "rhobeg": 0.5, "tol": 1e-4})
            dt = time.perf_counter() - t0
            c_opt = assign_params(ansatz_s, params_s, res.x)
            sim_opt = StatevectorSimulator(c_opt)
            probs_opt = sim_opt.probs()
            bs = top_bitstring(probs_opt)
            e_final = expectation_from_probs(probs_opt, h, J)
            results[f"shots_{shots}"] = {
                "shots": shots,
                "final_energy": float(e_final),
                "energy_error": float(abs(e_final - e_exact)),
                "n_evals": eval_count_s["n"],
                "time_s": float(dt),
                "bitstring": bs,
                "modes_correct": int(np.sum(bitstring_to_x(bs) == ex.x_opt)),
                "energy_history": history_s,
            }
            print(f"  [shots={shots}] E={e_final:.4e}  evals={eval_count_s['n']}  "
                  f"time={dt:.2f}s  match={int(np.sum(bitstring_to_x(bs) == ex.x_opt))}/{n}")
        except Exception as exc:
            results[f"shots_{shots}"] = {"error": str(exc)}
            print(f"  [shots={shots}] FAILED: {exc}")

    return {
        "experiment": "B_shot_noise",
        "e_exact": float(e_exact),
        "x_exact": ex.x_opt.astype(int).tolist(),
        "depth": depth,
        "results": results,
    }


# ── 实验 C：多问题实例统计分析 ─────────────────────────────────────────
def expC_multiple_instances(n_instances=10, depth=2, max_iter=150):
    """在 10 个随机 QUBO 实例上对比 exact / gradient / VQE。"""
    all_results = []

    for i in range(n_instances):
        seed = 42 + i
        data = generate_synthetic_data(noise_level=0.02, seed=seed)
        Q = qubo_from_least_squares(data.A, data.d_noisy)
        h, J = qubo_to_ising(Q)
        n = len(h)

        # 经典精确
        ex = solve_classical_exact(h, J, data.A, data.d_noisy)
        # 经典梯度
        gd = solve_classical_gradient(data.A, data.d_noisy, h, J, seed=seed)
        # VQE 模拟器
        from vqe import vqe_simulator
        vqe_res = vqe_simulator(h, J, data.A, data.d_noisy, depth=depth,
                                max_iter=max_iter, seed=seed, verbose=False)

        vqe_match = int(np.sum(vqe_res.optimal_x == ex.x_opt))
        gd_match = int(np.sum(gd.x_opt == ex.x_opt))

        all_results.append({
            "instance": i,
            "seed": seed,
            "x_true": data.x_true.astype(int).tolist(),
            "x_exact": ex.x_opt.astype(int).tolist(),
            "x_gradient": gd.x_opt.astype(int).tolist(),
            "x_vqe": vqe_res.optimal_x.astype(int).tolist(),
            "e_exact": float(ex.energy),
            "e_gradient": float(gd.energy),
            "e_vqe": float(vqe_res.optimal_energy),
            "gradient_match": gd_match,
            "vqe_match": vqe_match,
            "n_modes": n,
            "vqe_time_s": float(vqe_res.time_s),
            "exact_time_s": float(ex.time_s),
            "gradient_time_s": float(gd.time_s),
        })
        print(f"  [实例 {i}] exact_match={vqe_match}/{n}  grad_match={gd_match}/{n}  "
              f"e_vqe={vqe_res.optimal_energy:.4e}")

    # 统计汇总
    vqe_matches = [r["vqe_match"] for r in all_results]
    gd_matches = [r["gradient_match"] for r in all_results]
    vqe_errors = [abs(r["e_vqe"] - r["e_exact"]) for r in all_results]
    gd_errors = [abs(r["e_gradient"] - r["e_exact"]) for r in all_results]

    summary = {
        "n_instances": n_instances,
        "vqe_match_mean": float(np.mean(vqe_matches)),
        "vqe_match_std": float(np.std(vqe_matches)),
        "gradient_match_mean": float(np.mean(gd_matches)),
        "gradient_match_std": float(np.std(gd_matches)),
        "vqe_energy_error_mean": float(np.mean(vqe_errors)),
        "vqe_energy_error_std": float(np.std(vqe_errors)),
        "gradient_energy_error_mean": float(np.mean(gd_errors)),
        "gradient_energy_error_std": float(np.std(gd_errors)),
        "vqe_perfect_recovery_rate": float(np.mean([m == 4 for m in vqe_matches])),
        "gradient_perfect_recovery_rate": float(np.mean([m == 4 for m in gd_matches])),
    }

    return {
        "experiment": "C_multiple_instances",
        "instances": all_results,
        "summary": summary,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("期刊补充实验：优化器对比 / shot噪声 / 多实例统计")
    print("=" * 70)

    # 用标准实例
    data = generate_synthetic_data(noise_level=0.02, seed=42)
    Q = qubo_from_least_squares(data.A, data.d_noisy)
    h, J = qubo_to_ising(Q)

    print("\n--- 实验A：优化器对比 ---")
    resA = expA_optimizer_comparison(data, h, J, depth=2, max_iter=200)
    config.save_result("suppA_optimizer", resA)

    print("\n--- 实验B：shot噪声分析 ---")
    resB = expB_shot_noise_analysis(data, h, J, depth=2, max_iter=150)
    config.save_result("suppB_shot_noise", resB)

    print("\n--- 实验C：多实例统计 ---")
    resC = expC_multiple_instances(n_instances=10, depth=2, max_iter=150)
    config.save_result("suppC_instances", resC)

    print("\n=== 汇总 ===")
    print(f"实验A 优化器: {list(resA['results'].keys())}")
    print(f"实验B shot级别: {[k for k in resB['results'].keys()]}")
    print(f"实验C VQE完美恢复率: {resC['summary']['vqe_perfect_recovery_rate']:.0%}")
    print(f"实验C 梯度完美恢复率: {resC['summary']['gradient_perfect_recovery_rate']:.0%}")
    print(f"实验C VQE匹配均值: {resC['summary']['vqe_match_mean']:.2f}/4")
    print(f"实验C 梯度匹配均值: {resC['summary']['gradient_match_mean']:.2f}/4")
