from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
import random


@dataclass
class Node:
    state: Dict[str, Any]
    parent: Optional["Node"] = None
    action_from_parent: Optional[Any] = None

    children: Dict[Any, "Node"] = field(default_factory=dict)
    untried_actions: List[Any] = field(default_factory=list)

    N: int = 0
    Q: float = 0.0  # 累计 reward
    in_flight: int = 0  # virtual loss: 当前有多少个 rollout 正在经过/占用该节点

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def mean_value(self) -> float:
        return self.Q / self.N if self.N > 0 else float("-inf")


def uct_score(child: Node, parent_visits: int, C: float, virtual_loss: float = 0.3) -> float:
    visits = child.N + child.in_flight
    if visits == 0:
        return float("inf")

    # Q 用虚拟惩罚降低，逼迫其他 worker 去别的分支
    q_eff = child.Q - virtual_loss * child.in_flight
    exploit = q_eff / visits

    pv = max(parent_visits, 1)
    explore = C * math.sqrt(math.log(pv) / visits)
    return exploit + explore


def best_child(node: Node, C: float, virtual_loss: float = 0.3) -> Node:
    assert node.children, "no children"
    pv = node.N + node.in_flight
    return max(node.children.values(), key=lambda ch: uct_score(ch, pv, C, virtual_loss=virtual_loss))

def backprop(node: Node, reward: float) -> None:
    cur = node
    while cur is not None:
        cur.N += 1
        cur.Q += reward
        cur = cur.parent