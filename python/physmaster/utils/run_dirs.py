from __future__ import annotations
import os
import time
from dataclasses import dataclass

@dataclass
class RunDirs:
    run_id: str
    base: str
    nodes_dir: str

def create_run(root: str = "runs") -> RunDirs:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(root, run_id)
    nodes_dir = os.path.join(base, "nodes")
    os.makedirs(nodes_dir, exist_ok=True)
    return RunDirs(run_id=run_id, base=base, nodes_dir=nodes_dir)

def node_dir(r: RunDirs, node_name: str) -> str:
    d = os.path.join(r.nodes_dir, node_name)
    os.makedirs(d, exist_ok=True)
    return d