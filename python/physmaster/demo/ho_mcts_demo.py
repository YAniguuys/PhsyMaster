from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, List

import numpy as np
from rich import print
from rich.console import Console

from physmaster.tools.cpp_worker import CppEngineClient, CppEngineError
from physmaster.mcts.core import Node, best_child, backprop

console = Console()


def make_dt_candidates() -> List[float]:
    # 离散动作空间：你也可以换成 logspace 更密
    return [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def reward_from_result(drift: float, runtime_ms: float, tol: float) -> float:
    """
    一个简单且可解释的 reward：
    - drift <= tol: 接近 1
    - drift >> tol: 接近 0
    同时对 runtime 做轻微惩罚，避免无限缩小 dt
    """
    # 数值稳定项
    drift = float(drift)
    runtime_ms = float(runtime_ms)

    # 误差项（越小越好）
    if drift <= 0:
        err_score = 1.0
    else:
        # 以 log 比例惩罚：drift=tol -> 1; drift=10*tol -> ~0.5; drift=100*tol -> ~0.33
        err_score = 1.0 / (1.0 + math.log10(drift / tol + 1.0))

    # 时间项（越小越好）
    time_penalty = 0.02 * (runtime_ms / 10.0)  # 温和
    r = max(0.0, err_score - time_penalty)
    return float(r)


async def evaluate_dt(engine: CppEngineClient, dt: float, *, omega: float, x0: float, v0: float, steps: int, tol: float) -> float:
    resp = await engine.call_run_kernel(
        kernel="ho_energy_drift_rk4",
        dtype="float64",
        omega=omega,
        x0=x0,
        v0=v0,
        dt=float(dt),
        steps=int(steps),
    )
    if not resp.ok:
        # 引擎错误 -> 极低 reward
        return 0.0

    result = resp.result
    assert result is not None
    drift = result["drift_max_abs"]
    runtime_ms = result["runtime_ms"]
    return reward_from_result(drift=drift, runtime_ms=runtime_ms, tol=tol)


async def mcts_search_dt(engine: CppEngineClient, *, iters: int = 40) -> Dict[str, Any]:
    # “任务”配置（你可以改成命令行参数）
    omega = 1.0
    x0, v0 = 1.0, 0.0
    total_time = 200.0
    tol = 1e-9

    actions = make_dt_candidates()

    root = Node(state={"stage": "choose_dt"})
    root.untried_actions = actions.copy()

    # 为了有点随机性（更像真实搜索）
    rng = np.random.default_rng(0)

    for k in range(iters):
        node = root

        # Selection
        while node.is_fully_expanded() and node.children:
            node = best_child(node, C=math.sqrt(2.0))

        # Expansion
        if node.untried_actions:
            a = node.untried_actions.pop(int(rng.integers(0, len(node.untried_actions))))
            child_state = {"dt": float(a)}
            child = Node(state=child_state, parent=node, action_from_parent=a)
            child.untried_actions = []  # 叶子：一次评估就结束（最小 demo）
            node.children[a] = child
            node = child

        # Simulation/Evaluation
        dt = node.state["dt"]
        steps = int(total_time / dt)
        r = await evaluate_dt(engine, dt, omega=omega, x0=x0, v0=v0, steps=steps, tol=tol)

        # Backprop
        backprop(node, r)

    # 选平均 reward 最大的 dt
    best = max(root.children.values(), key=lambda ch: ch.Q / ch.N)
    best_dt = best.state["dt"]

    # 再跑一次拿到可展示的结构化结果
    steps = int(200.0 / best_dt)
    resp = await engine.call_run_kernel(
        kernel="ho_energy_drift_rk4",
        dtype="float64",
        omega=1.0,
        x0=1.0,
        v0=0.0,
        dt=float(best_dt),
        steps=int(steps),
    )
    return {"best_dt": best_dt, "engine_result": resp.result, "root_stats": {"N": root.N, "children": len(root.children)}}


async def main(engine_path: str):
    engine = CppEngineClient(engine_path, timeout_s=10.0)
    await engine.start()
    try:
        out = await mcts_search_dt(engine, iters=50)
        print("[bold green]MCTS search done.[/bold green]")
        print(out)
    finally:
        await engine.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m physmaster.demo.ho_mcts_demo <path_to_physengine_server>")
        raise SystemExit(2)
    asyncio.run(main(sys.argv[1]))