"""Delayed neighbor messages.

A message carries a source, a sequence identity, a destination, and the tick
it may be read. It is invisible before that tick. Relays forward one hop per
delivery; a cut edge drops the packet instead of inventing a route. The same
``(origin, sequence_id)`` is folded into a unit's posterior at most once.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Message:
    origin: int
    source: int
    dest: int
    sequence_id: int
    send_tick: int
    delivery_tick: int
    probe: str
    symbol: str
    hop_target: int
    ttl_hops: int = 8


@dataclass
class MessageQueue:
    pending: list[Message] = field(default_factory=list)
    next_sequence: int = 1
    dropped: int = 0
    delivered_count: int = 0

    def enqueue(self, message: Message) -> None:
        self.pending.append(message)

    def deliver(self, tick: int) -> list[Message]:
        due = [m for m in self.pending if m.delivery_tick <= tick]
        self.pending = [m for m in self.pending if m.delivery_tick > tick]
        self.delivered_count += len(due)
        return due

    def fresh_sequence(self) -> int:
        seq = self.next_sequence
        self.next_sequence += 1
        return seq
