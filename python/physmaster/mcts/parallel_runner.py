from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, List, Tuple

from physmaster.mcts.core import Node, best_child


@dataclass
class MCTSConfig:
    exploration_C: float = math.sqrt(2.0)
    virtual_loss: float = 0.3
    concurrency: int = 4
    rollouts: int = 200


def _select_and_expand(root: Node, *, cfg: MCTSConfig, rng_int: Callable[[int], int]) -> Tuple[Node, List[Node]]:
    """
    在锁内调用：选择 + 扩展，并对路径施加 in_flight += 1（virtual loss 占用）。
    返回 (leaf, path_nodes_including_leaf)
    """
    node = root
    path = [node]

    # Selection
    while node.is_fully_expanded() and node.children:
        node = best_child(node, C=cfg.exploration_C, virtual_loss=cfg.virtual_loss)
        path.append(node)

    # Expansion
    if node.untried_actions:
        idx = rng_int(len(node.untried_actions))
        a = node.untried_actions.pop(idx)
        child = Node(state={"dt": float(a)}, parent=node, action_from_parent=a)
        child.untried_actions = []  # 这个 demo：叶子就评估一次
        node.children[a] = child
        node = child
        path.append(node)

    # Apply virtual occupancy
    for n in path:
        n.in_flight += 1

    return node, path


def _complete_backprop(path: List[Node], reward: float) -> None:
    """
    在锁内调用：释放 in_flight，并做真实回传（N+=1, Q+=reward）
    """
    for n in path:
        n.in_flight -= 1
        if n.in_flight < 0:
            n.in_flight = 0
        n.N += 1
        n.Q += reward


async def run_parallel_mcts(
    root: Node,
    *,
    cfg: MCTSConfig,
    evaluate_leaf: Callable[[Node], Awaitable[float]],
    rng_int: Callable[[int], int],
) -> None:
    """
    并行 MCTS：多个 worker 同时做 rollout，但树的结构修改与统计回传都在锁内。
    """
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(cfg.concurrency)

    async def one_rollout(_: int) -> None:
        async with sem:
            async with lock:
                leaf, path = _select_and_expand(root, cfg=cfg, rng_int=rng_int)

            # 锁外评估（耗时都在这里）
            r = await evaluate_leaf(leaf)

            async with lock:
                _complete_backprop(path, r)

    await asyncio.gather(*[one_rollout(i) for i in range(cfg.rollouts)])