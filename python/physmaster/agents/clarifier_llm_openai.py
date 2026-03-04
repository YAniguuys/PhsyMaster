from __future__ import annotations
import os
import json
from typing import Any
from pydantic import ValidationError
from openai import OpenAI

from physmaster.schemas.task import StructuredTask

_SYSTEM = """You are a physics research task clarifier.
Return STRICT JSON only. No markdown. No extra keys.
Schema:
{
  "topic": str,
  "domain": str,
  "task_type": "EngineeringComputation"|"HypothesisTesting"|"OpenEndedExploration"|"PhenomenologicalAnalysis",
  "goal": str,
  "constraints": [str, ...],
  "subtasks": [{"subtask_id":str,"title":str,"description":str,"expected_output":str}, ...]
}
"""

def clarify(query: str) -> StructuredTask:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    model = os.environ.get("OPENAI_MODEL", "gpt-5.2")  # 你可改
    client = OpenAI(api_key=api_key)

    resp = client.responses.create(
        model=model,
        instructions=_SYSTEM,
        input=query,
    )
    text = resp.output_text.strip()
    data: Any = json.loads(text)
    try:
        return StructuredTask.model_validate(data)
    except ValidationError as e:
        raise RuntimeError(f"LLM output JSON schema invalid: {e}\nRAW={text}")