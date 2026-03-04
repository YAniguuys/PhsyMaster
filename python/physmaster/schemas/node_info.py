from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal

NodeType = Literal["draft", "improve", "revise"]
NodeStatus = Literal["running", "complete", "failed_soft", "failed_hard"]

class NodeInfo(BaseModel):
    subtask_id: str
    subtask_title: str
    subtask_text: str

    node_type: NodeType = "draft"
    status: NodeStatus = "running"

    parent_summary: str = ""
    rag_snippets: List[str] = Field(default_factory=list)

    metrics: Dict[str, Any] = Field(default_factory=dict)
    critique: str = ""
    reward: float = 0.0

    artifacts_dir: str = ""