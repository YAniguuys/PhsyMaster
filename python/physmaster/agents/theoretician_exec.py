from __future__ import annotations
from typing import Dict, Any
from physmaster.tools.cpp_worker import CppEngineClient

async def run_ho_dt_trial(engine: CppEngineClient, *, dt: float, total_time: float = 200.0) -> Dict[str, Any]:
    steps = int(total_time / dt)
    resp = await engine.call_run_kernel(
        kernel="ho_energy_drift_rk4",
        dtype="float64",
        omega=1.0, x0=1.0, v0=0.0,
        dt=float(dt), steps=int(steps),
    )
    if not resp.ok or resp.result is None:
        raise RuntimeError(f"Engine failed: {resp.error}")
    return resp.result