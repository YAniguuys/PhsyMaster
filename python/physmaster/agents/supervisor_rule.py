from __future__ import annotations
import math
from typing import Dict, Any, Tuple

def score_and_critique(engine_result: Dict[str, Any], rag_snippets: list[str]) -> Tuple[float, str, str]:
    """
    返回: (reward, summary, critique)
    规则版：用 drift 做主指标 + runtime 轻惩罚
    """
    drift = float(engine_result.get("drift_max_abs", 1e9))
    runtime_ms = float(engine_result.get("runtime_ms", 1e9))

    tol = 1e-9
    err_score = 1.0 / (1.0 + math.log10(drift / tol + 1.0))
    time_penalty = 0.02 * (runtime_ms / 10.0)
    reward = max(0.0, err_score - time_penalty)

    summary = f"drift_max_abs={drift:.3e}, runtime_ms={runtime_ms:.3f}"
    critique = (
        "Good: float64 enforced; energy drift metric is grounded.\n"
        "If drift too large: decrease dt or use symplectic integrator.\n"
        "If runtime too slow: increase dt or reduce total time/steps.\n"
        f"Evidence used: {len(rag_snippets)} RAG snippet(s)."
    )
    return reward, summary, critique