from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass
from typing import Any, Dict, Optional

import orjson


class CppEngineError(RuntimeError):
    pass


@dataclass
class EngineResponse:
    ok: bool
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


class CppEngineClient:
    """
    通过 stdin/stdout 与 C++ 引擎进程通信（JSON 每行一条）。
    - 进程级隔离
    - 强制 dtype=float64（由 C++ 端硬拒绝）
    - 每个请求都有 id，对应 future 回填
    """
    def __init__(self, exe_path: str, *, timeout_s: float = 30.0):
        self.exe_path = exe_path
        self.timeout_s = timeout_s

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._id_iter = itertools.count(1)
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        if self._proc is not None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            self.exe_path,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert self._proc.stdout is not None
        self._reader_task = asyncio.create_task(self._stdout_reader())

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self._proc:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None

    async def _stdout_reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = await self._proc.stdout.readline()
            if not line:
                break
            try:
                msg = orjson.loads(line)
            except Exception:
                continue
            req_id = msg.get("id", None)
            if req_id is None:
                continue
            fut = self._pending.pop(req_id, None)
            if fut and not fut.done():
                fut.set_result(msg)

    async def call_run_kernel(self, *, kernel: str, dtype: str = "float64", **params: Any) -> EngineResponse:
        if self._proc is None:
            raise CppEngineError("CppEngineClient not started. Call await start().")
        assert self._proc.stdin is not None

        req_id = next(self._id_iter)
        req = {
            "id": req_id,
            "method": "run_kernel",
            "params": {"kernel": kernel, "dtype": dtype, **params},
        }

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut

        self._proc.stdin.write(orjson.dumps(req) + b"\n")
        await self._proc.stdin.drain()

        try:
            msg = await asyncio.wait_for(fut, timeout=self.timeout_s)
        except asyncio.TimeoutError as e:
            self._pending.pop(req_id, None)
            raise CppEngineError(f"engine timeout after {self.timeout_s}s") from e

        if "error" in msg:
            return EngineResponse(ok=False, error=msg["error"])
        return EngineResponse(ok=True, result=msg["result"])