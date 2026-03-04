from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from physmaster.tools.cpp_worker import EngineResponse


@dataclass
class DebugOutcome:
    ok: bool
    attempts: int
    last_error: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None


def classify_error(err: Dict[str, Any]) -> str:
    # 统一入口：尽量使用 C++ 提供的 category
    cat = (err.get("category") or "").upper()
    if cat:
        return cat
    code = (err.get("code") or "").upper()
    if "DTYPE" in code:
        return "DTYPE"
    if "PARAM" in code:
        return "PARAMS"
    if "KERNEL" in code:
        return "KERNEL"
    return "UNKNOWN"


def propose_fix(category: str, req_params: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """
    规则版修复策略（后续你接 LLM：这里就变成 LLM Debugger 的输出）。
    返回：(can_fix, new_params, note)
    """
    new_params = dict(req_params)

    if category == "DTYPE":
        new_params["dtype"] = "float64"
        return True, new_params, "force dtype=float64"
    if category == "PARAMS":
        # demo：如果 dt<=0 则修正；真实场景你会更复杂
        if "dt" in new_params and (new_params["dt"] is None or new_params["dt"] <= 0):
            new_params["dt"] = 0.01
            return True, new_params, "fix dt to 0.01"
        return False, new_params, "no param fix rule matched"
    if category == "KERNEL":
        # demo：fallback
        new_params["kernel"] = "ho_energy_drift_rk4"
        return True, new_params, "fallback kernel to ho_energy_drift_rk4"

    return False, new_params, "no fix strategy"


async def run_kernel_with_debug(client, *, kernel: str, dtype: str, max_attempts: int = 3, **params: Any) -> DebugOutcome:
    """
    自动 debug 回路：失败 → 分类 → 修复 → 重试
    """
    req = {"kernel": kernel, "dtype": dtype, **params}
    last_error = None

    for attempt in range(1, max_attempts + 1):
        resp: EngineResponse = await client.call_run_kernel(**req)
        if resp.ok and resp.result is not None:
            return DebugOutcome(ok=True, attempts=attempt, result=resp.result)

        last_error = resp.error or {"code": "ERR_UNKNOWN", "message": "unknown"}
        category = classify_error(last_error)
        can_fix, new_req, note = propose_fix(category, req)

        if not can_fix:
            return DebugOutcome(ok=False, attempts=attempt, last_error=last_error)

        req = new_req

    return DebugOutcome(ok=False, attempts=max_attempts, last_error=last_error)