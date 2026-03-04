from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Literal, Optional

TaskType = Literal[
    "EngineeringComputation",
    "HypothesisTesting",
    "OpenEndedExploration",
    "PhenomenologicalAnalysis",
]

class Subtask(BaseModel):
    subtask_id: str
    title: str
    description: str
    expected_output: str = ""

class StructuredTask(BaseModel):
    topic: str
    domain: str
    task_type: TaskType
    goal: str
    constraints: List[str] = Field(default_factory=list)
    subtasks: List[Subtask]