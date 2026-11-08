"""The order queue.

New orders enter the tail; a free cook takes the head (FIFO, arms A/B) or the
order the scheduler selects (least-slack, arms C/C-minus). The queue holds order
ids only; the jobs live in :class:`~jobshop.state.State`.
"""

from __future__ import annotations

from collections import deque
from typing import Optional


class OrderQueue:
    def __init__(self) -> None:
        self._q: deque[str] = deque()

    def __len__(self) -> int:
        return len(self._q)

    def __contains__(self, order_id: str) -> bool:
        return order_id in self._q

    def enqueue(self, order_id: str) -> None:
        if order_id not in self._q:
            self._q.append(order_id)

    def peek_fifo(self) -> Optional[str]:
        return self._q[0] if self._q else None

    def ids(self) -> list[str]:
        return list(self._q)

    def remove(self, order_id: str) -> None:
        try:
            self._q.remove(order_id)
        except ValueError:
            pass

    def pop_fifo(self) -> Optional[str]:
        return self._q.popleft() if self._q else None
