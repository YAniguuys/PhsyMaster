from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, List

import numpy as np
from rich import print

from physmaster.mcts.core import Node
from physmaster.mcts.parallel_runner import MCTSConfig, run_parallel_mcts
from physmaster.tools.engine_pool import EnginePool


def make_dt_candidates() -> List[float]:
    return [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def reward_from_drift(drift: float, tol: float = 1e-9) -> float:
    if drift <= 0:
        return 1.0
    return float(1.0 / (1.0 + math.log10(drift / tol + 1.0)))


async def main(engine_path: str, *, pool_size: int = 4, rollouts: int = 200, concurrency: int = 4):
    pool = EnginePool(engine_path, size=pool_size, timeout_s=10.0)
    await pool.start()

    try:
        print(f"[cyan]Engine pool PIDs:[/cyan] {pool.pids()}")

        root = Node(state={"stage": "choose_dt"})
        root.untried_actions = make_dt_candidates()

        rng = np.random.default_rng(0)
        rng_int = lambda n: int(rng.integers(0, n))

        async def eval_leaf(node: Node) -> float:
            dt = float(node.state["dt"])
            total_time = 200.0
            steps = int(total_time / dt)

            h = await pool.acquire()
            try:
                resp = await h.client.call_run_kernel(
                    kernel="ho_energy_drift_rk4",
                    dtype="float64",
                    omega=1.0, x0=1.0, v0=0.0,
                    dt=dt, steps=steps,
                )
            finally:
                await pool.release(h)

            if not resp.ok or resp.result is None:
                return 0.0
            drift = float(resp.result["drift_max_abs"])
            return reward_from_drift(drift)

        cfg = MCTSConfig(rollouts=rollouts, concurrency=concurrency, virtual_loss=0.3, exploration_C=math.sqrt(2.0))
        await run_parallel_mcts(root, cfg=cfg, evaluate_leaf=eval_leaf, rng_int=rng_int)

        best = max(root.children.values(), key=lambda ch: ch.Q / ch.N)
        print("[bold green]Parallel MCTS done.[/bold green]")
        print({
            "best_dt": best.state["dt"],
            "best_mean_reward": best.Q / best.N,
            "root_N": root.N,
            "children": len(root.children),
        })

    finally:
        await pool.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m physmaster.demo.ho_parallel_mcts_demo <path_to_physengine_server>")
        raise SystemExit(2)
    asyncio.run(main(sys.argv[1]))