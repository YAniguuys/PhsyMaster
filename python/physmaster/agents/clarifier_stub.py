from __future__ import annotations
from physmaster.schemas.task import StructuredTask, Subtask

def clarify(query: str) -> StructuredTask:
    # 先做一个固定的结构化输出（保证系统可跑通）
    return StructuredTask(
        topic="HO numerical verification",
        domain="Classical mechanics / numerical methods",
        task_type="EngineeringComputation",
        goal=query,
        constraints=[
            "Use float64 only",
            "Prefer stable numerical integration",
            "Provide measurable verification metric: energy drift",
        ],
        subtasks=[
            Subtask(
                subtask_id="S1",
                title="Tune dt for HO RK4 energy drift",
                description="Search dt candidates and choose one that minimizes energy drift with acceptable runtime.",
                expected_output="Best dt and energy drift metrics",
            )
        ],
    )