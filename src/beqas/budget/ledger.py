from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
from pathlib import Path
import threading
import time


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Reservation:
    request_id: str
    reserved_shots: int
    phase: str
    purpose: str
    created_at: float


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    sequence: int
    timestamp: float
    request_id: str
    action: str
    phase: str
    purpose: str
    reserved_shots: int
    charged_shots: int
    spent_after: int
    pending_after: int


class BudgetLedger:
    """Thread-safe, idempotent shot ledger shared by every evaluator."""

    def __init__(self, limit: int, reserved_final: int) -> None:
        if limit <= 0 or reserved_final < 0 or reserved_final >= limit:
            raise ValueError("require 0 <= reserved_final < limit")
        self.limit = int(limit)
        self.reserved_final = int(reserved_final)
        self._pending: dict[str, Reservation] = {}
        self._settled: dict[str, int] = {}
        self._spent_search = 0
        self._spent_final = 0
        self._events: list[LedgerEvent] = []
        self._lock = threading.RLock()

    @property
    def spent(self) -> int:
        return self._spent_search + self._spent_final

    @property
    def pending(self) -> int:
        return sum(request.reserved_shots for request in self._pending.values())

    @property
    def spent_search(self) -> int:
        return self._spent_search

    @property
    def spent_final(self) -> int:
        return self._spent_final

    @property
    def pending_search(self) -> int:
        return sum(r.reserved_shots for r in self._pending.values() if r.phase == "search")

    @property
    def pending_final(self) -> int:
        return sum(r.reserved_shots for r in self._pending.values() if r.phase == "final")

    @property
    def remaining_search(self) -> int:
        return self.limit - self.reserved_final - self._spent_search - self.pending_search

    @property
    def remaining_final(self) -> int:
        return self.reserved_final - self._spent_final - self.pending_final

    @property
    def remaining(self) -> int:
        return self.limit - self.spent - self.pending

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        return tuple(self._events)

    def can_reserve(self, shots: int, phase: str = "search") -> bool:
        if shots < 0:
            return False
        if phase == "search":
            return shots <= self.remaining_search
        if phase == "final":
            return shots <= self.remaining_final
        raise ValueError("phase must be 'search' or 'final'")

    def reserve(self, request_id: str, shots: int, *, phase: str, purpose: str) -> bool:
        """Reserve shots. Returns False for an already known request ID."""
        if shots <= 0:
            raise ValueError("shots must be positive")
        with self._lock:
            if request_id in self._pending or request_id in self._settled:
                return False
            if not self.can_reserve(shots, phase):
                raise BudgetExceeded(f"cannot reserve {shots} {phase} shots")
            request = Reservation(request_id, int(shots), phase, purpose, time.time())
            self._pending[request_id] = request
            self._record(request, "reserve", 0)
            self._assert_invariants()
            return True

    def commit(self, request_id: str, actual_shots: int | None = None) -> int:
        """Settle a request once; None conservatively charges the full reservation."""
        with self._lock:
            if request_id in self._settled:
                return self._settled[request_id]
            if request_id not in self._pending:
                raise KeyError(f"unknown request_id: {request_id}")
            request = self._pending.pop(request_id)
            charged = request.reserved_shots if actual_shots is None else int(actual_shots)
            if charged < 0 or charged > request.reserved_shots:
                self._pending[request_id] = request
                raise ValueError("actual shots must be within the reservation")
            if request.phase == "search":
                self._spent_search += charged
            else:
                self._spent_final += charged
            self._settled[request_id] = charged
            self._record(request, "commit_unknown" if actual_shots is None else "commit", charged)
            self._assert_invariants()
            return charged

    def cancel(self, request_id: str) -> bool:
        """Release only a request known not to have executed."""
        with self._lock:
            if request_id in self._settled:
                return False
            request = self._pending.pop(request_id, None)
            if request is None:
                return False
            self._record(request, "cancel", 0)
            self._assert_invariants()
            return True

    def _record(self, request: Reservation, action: str, charged: int) -> None:
        self._events.append(
            LedgerEvent(
                sequence=len(self._events) + 1,
                timestamp=time.time(),
                request_id=request.request_id,
                action=action,
                phase=request.phase,
                purpose=request.purpose,
                reserved_shots=request.reserved_shots,
                charged_shots=charged,
                spent_after=self.spent,
                pending_after=self.pending,
            )
        )

    def _assert_invariants(self) -> None:
        if self.spent + self.pending > self.limit:
            raise AssertionError("spent + pending exceeds total budget")
        if self._spent_search + self.pending_search > self.limit - self.reserved_final:
            raise AssertionError("search consumed the final-confirmation reserve")
        if self._spent_final + self.pending_final > self.reserved_final:
            raise AssertionError("final confirmation exceeded its reserve")

    def write_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(LedgerEvent.__dataclass_fields__)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(asdict(event) for event in self._events)

