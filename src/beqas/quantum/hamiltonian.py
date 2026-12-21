from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True, slots=True)
class PauliTerm:
    coefficient: float
    pauli: str

    def __post_init__(self) -> None:
        normalized = self.pauli.upper()
        if not normalized or any(p not in "IXYZ" for p in normalized):
            raise ValueError(f"invalid Pauli string: {self.pauli}")
        if not math.isfinite(self.coefficient):
            raise ValueError("coefficient must be finite")
        object.__setattr__(self, "pauli", normalized)
        object.__setattr__(self, "coefficient", float(self.coefficient))

    @property
    def is_identity(self) -> bool:
        return set(self.pauli) == {"I"}


@dataclass(frozen=True, slots=True)
class Hamiltonian:
    n_qubits: int
    terms: tuple[PauliTerm, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", tuple(self.terms))
        if self.n_qubits < 1:
            raise ValueError("n_qubits must be positive")
        if any(len(term.pauli) != self.n_qubits for term in self.terms):
            raise ValueError("all Pauli strings must match n_qubits")

    @property
    def identity_offset(self) -> float:
        return sum(term.coefficient for term in self.terms if term.is_identity)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_qubits": self.n_qubits,
            "terms": [{"coefficient": t.coefficient, "pauli": t.pauli} for t in self.terms],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Hamiltonian":
        terms = tuple(PauliTerm(float(t["coefficient"]), str(t["pauli"])) for t in data["terms"])  # type: ignore[index]
        return cls(int(data["n_qubits"]), terms)


@dataclass(frozen=True, slots=True)
class MeasurementGroup:
    group_id: str
    basis: str
    terms: tuple[PauliTerm, ...]

    @property
    def bound(self) -> float:
        return sum(abs(term.coefficient) for term in self.terms)


def qwc_compatible(left: str, right: str) -> bool:
    return all(a == "I" or b == "I" or a == b for a, b in zip(left, right))


def _group_basis(terms: Iterable[PauliTerm]) -> str:
    terms = tuple(terms)
    width = len(terms[0].pauli)
    basis: list[str] = []
    for index in range(width):
        non_identity = {term.pauli[index] for term in terms if term.pauli[index] != "I"}
        if len(non_identity) > 1:
            raise ValueError("terms are not qubit-wise commuting")
        basis.append(next(iter(non_identity), "Z"))
    return "".join(basis)


def group_qwc(hamiltonian: Hamiltonian) -> tuple[MeasurementGroup, ...]:
    """Greedy deterministic qubit-wise-commuting grouping."""
    bins: list[list[PauliTerm]] = []
    measured = [term for term in hamiltonian.terms if not term.is_identity and term.coefficient != 0]
    measured.sort(key=lambda term: (-sum(p != "I" for p in term.pauli), term.pauli))
    for term in measured:
        for bucket in bins:
            if all(qwc_compatible(term.pauli, other.pauli) for other in bucket):
                bucket.append(term)
                break
        else:
            bins.append([term])
    return tuple(
        MeasurementGroup(f"g{index}", _group_basis(bucket), tuple(bucket))
        for index, bucket in enumerate(bins)
    )


def ising_hamiltonian(n_qubits: int, field: float = 1.0) -> Hamiltonian:
    terms: list[PauliTerm] = []
    for q in range(n_qubits - 1):
        pauli = ["I"] * n_qubits
        pauli[q] = pauli[q + 1] = "Z"
        terms.append(PauliTerm(-1.0, "".join(pauli)))
    for q in range(n_qubits):
        pauli = ["I"] * n_qubits
        pauli[q] = "X"
        terms.append(PauliTerm(-float(field), "".join(pauli)))
    return Hamiltonian(n_qubits, tuple(terms))


def from_task(task):
    n = int(task["n_qubits"])
    kind = task["type"]
    if kind == "ising":
        return ising_hamiltonian(n, float(task.get("field", 1)))
    if kind == "ghz":
        # The unique simultaneous +1 eigenstate of X^n and all neighboring ZZ.
        terms = [PauliTerm(-1, "X"*n)]
        terms.extend(PauliTerm(-1, "I"*q+"ZZ"+"I"*(n-q-2)) for q in range(n-1))
        return Hamiltonian(n, tuple(terms))
    if kind == "pauli":
        terms = {}
        for line in task["pauli"].splitlines():
            if line.strip():
                weight, word = line.upper().split()
                terms[word] = terms.get(word, 0) + float(weight)
        h = Hamiltonian(n, tuple(PauliTerm(w, p) for p, w in terms.items() if w))
        if not group_qwc(h):
            raise ValueError("empty Hamiltonian")
        return h
    raise ValueError("unknown task")

