from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List

from physmaster.tools.cpp_worker import CppEngineClient


@dataclass
class EngineHandle:
    client: CppEngineClient


class EnginePool:
    """
    一个简单但很实用的池：
    - 预启动 size 个 C++ 引擎进程
    - 用 asyncio.Queue 做资源分配
    """
    def __init__(self, exe_path: str, *, size: int, timeout_s: float = 30.0):
        if size <= 0:
            raise ValueError("size must be > 0")
        self.exe_path = exe_path
        self.size = size
        self.timeout_s = timeout_s

        self._clients: List[CppEngineClient] = []
        self._q: asyncio.Queue[CppEngineClient] = asyncio.Queue()

    async def start(self) -> None:
        self._clients = [CppEngineClient(self.exe_path, timeout_s=self.timeout_s) for _ in range(self.size)]
        await asyncio.gather(*[c.start() for c in self._clients])
        for c in self._clients:
            self._q.put_nowait(c)

    async def close(self) -> None:
        await asyncio.gather(*[c.close() for c in self._clients])

    async def acquire(self) -> EngineHandle:
        c = await self._q.get()
        return EngineHandle(client=c)

    async def release(self, h: EngineHandle) -> None:
        await self._q.put(h.client)

    """ def pids(self) -> List[int]:
        # 仅用于观测：是否真的起了多个进程
        out = []
        for c in self._clients:
            pid = getattr(c, "pid", None)
            if pid is not None:
                out.append(pid)
        return out """
    
    def pids(self) -> List[int]:
        out = []
        for c in self._clients:
            if c._proc is not None:
                out.append(c._proc.pid)
        return out