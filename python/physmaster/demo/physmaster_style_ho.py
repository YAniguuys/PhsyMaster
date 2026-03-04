from __future__ import annotations
import asyncio
import json
import os
from rich import print

from physmaster.schemas.node_info import NodeInfo
from physmaster.rag.simple_rag import SimpleRAG
from physmaster.utils.run_dirs import create_run, node_dir
from physmaster.tools.cpp_worker import CppEngineClient
from physmaster.mcts.core import Node, best_child, backprop

from physmaster.agents.theoretician_exec import run_ho_dt_trial
from physmaster.agents.supervisor_rule import score_and_critique

# 选择 clarifier：优先 LLM（如果你设置了 key），否则 stub
def _clarify(query: str):
    use_llm = os.environ.get("OPENAI_API_KEY") is not None
    if use_llm:
        from physmaster.agents.clarifier_llm_openai import clarify
        return clarify(query)
    else:
        from physmaster.agents.clarifier_stub import clarify
        return clarify(query)

def dt_candidates():
    return [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]

async def main(engine_path: str, query: str):
    # === Pre-Task ===
    run = create_run()
    task = _clarify(query)

    with open(os.path.join(run.base, "task.json"), "w", encoding="utf-8") as f:
        f.write(task.model_dump_json(indent=2))

    rag = SimpleRAG("data/landau")
    rag.load()

    # 只取第一个 subtask 做最小 demo
    st = task.subtasks[0]
    rag_hits = rag.retrieve(st.description + " " + st.title, top_k=3)
    rag_snippets = [f"[{doc_id}]\n{snip}" for doc_id, snip in rag_hits]

    # === Task Execution (MCTS) ===
    engine = CppEngineClient(engine_path, timeout_s=10.0)
    await engine.start()
    try:
        root_info = NodeInfo(
            subtask_id=st.subtask_id,
            subtask_title=st.title,
            subtask_text=st.description,
            parent_summary="",
            rag_snippets=rag_snippets,
        )
        root = Node(state={"node_info": root_info.model_dump()})
        root.untried_actions = dt_candidates().copy()

        import numpy as np
        rng = np.random.default_rng(0)

        iters = 50
        for k in range(iters):
            node = root

            # selection
            while node.is_fully_expanded() and node.children:
                node = best_child(node, C=2**0.5)

            # expansion
            if node.untried_actions:
                a = node.untried_actions.pop(int(rng.integers(0, len(node.untried_actions))))
                child_info = NodeInfo(**root_info.model_dump())
                child = Node(state={"node_info": child_info.model_dump(), "dt": float(a)}, parent=node, action_from_parent=a)
                child.untried_actions = []
                node.children[a] = child
                node = child

            # evaluate
            dt = float(node.state["dt"])
            eng_result = await run_ho_dt_trial(engine, dt=dt)

            reward, summary, critique = score_and_critique(eng_result, rag_snippets)

            # store artifacts
            nd = node_dir(run, f"dt_{dt}".replace(".", "_"))
            with open(os.path.join(nd, "engine_result.json"), "w", encoding="utf-8") as f:
                json.dump(eng_result, f, indent=2)
            with open(os.path.join(nd, "critique.txt"), "w", encoding="utf-8") as f:
                f.write(critique + "\n")
                f.write("summary: " + summary + "\n")
                f.write(f"reward: {reward}\n")

            # backprop
            backprop(node, reward)

        best = max(root.children.values(), key=lambda ch: ch.Q / ch.N)
        best_dt = best.state["dt"]

        print("[bold green]PhysMaster-style demo done.[/bold green]")
        print({"run_id": run.run_id, "best_dt": best_dt, "artifacts": run.base})

    finally:
        await engine.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m physmaster.demo.physmaster_style_ho <engine_path> <query>")
        raise SystemExit(2)
    asyncio.run(main(sys.argv[1], sys.argv[2]))