from __future__ import annotations

import asyncio
from rich import print

from physmaster.tools.cpp_worker import CppEngineClient
from physmaster.tools.debug_loop import run_kernel_with_debug


async def main(engine_path: str):
    c = CppEngineClient(engine_path, timeout_s=10.0)
    await c.start()
    try:
        # 故意给 float32，让它失败，然后 debug loop 自动修回 float64
        out = await run_kernel_with_debug(
            c,
            kernel="ho_energy_drift_rk4",
            dtype="float32",      # 故意错
            omega=1.0, x0=1.0, v0=0.0,
            dt=0.01, steps=20000
        )
        print(out)
    finally:
        await c.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m physmaster.demo.debug_loop_demo <path_to_physengine_server>")
        raise SystemExit(2)
    asyncio.run(main(sys.argv[1]))