from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import uuid
from typing import Iterable, Sequence


PARAMETRIC_GATES = {"ry", "rz"}
SUPPORTED_GATES = PARAMETRIC_GATES | {"cnot"}


class ValidationError(ValueError):
    """Raised when a circuit genome violates the configured search space."""


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True, slots=True)
class GateSpec:
    gate_id: str
    type: str
    qubits: tuple[int, ...]
    parameter: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", self.type.lower())
        object.__setattr__(self, "qubits", tuple(int(q) for q in self.qubits))

    @classmethod
    def rotation(cls, gate_type: str, qubit: int, parameter: float) -> "GateSpec":
        return cls(new_id("g"), gate_type, (qubit,), float(parameter))

    @classmethod
    def cnot(cls, control: int, target: int) -> "GateSpec":
        return cls(new_id("g"), "cnot", (control, target), None)

    @property
    def is_parametric(self) -> bool:
        return self.type in PARAMETRIC_GATES

    def to_dict(self) -> dict[str, object]:
        return {
            "gate_id": self.gate_id,
            "type": self.type,
            "qubits": list(self.qubits),
            "parameter": self.parameter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "GateSpec":
        return cls(
            gate_id=str(data["gate_id"]),
            type=str(data["type"]),
            qubits=tuple(int(q) for q in data["qubits"]),  # type: ignore[arg-type]
            parameter=None if data.get("parameter") is None else float(data["parameter"]),
        )


@dataclass(frozen=True, slots=True)
class Genome:
    n_qubits: int
    gates: tuple[GateSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "gates", tuple(self.gates))

    @property
    def theta(self) -> tuple[float, ...]:
        return tuple(float(g.parameter) for g in self.gates if g.is_parametric)

    @property
    def parameter_count(self) -> int:
        return len(self.theta)

    @property
    def cnot_count(self) -> int:
        return sum(g.type == "cnot" for g in self.gates)

    @property
    def depth(self) -> int:
        wire_depth = [0] * self.n_qubits
        for gate in self.gates:
            layer = 1 + max(wire_depth[q] for q in gate.qubits)
            for q in gate.qubits:
                wire_depth[q] = layer
        return max(wire_depth, default=0)

    def with_theta(self, theta: Sequence[float]) -> "Genome":
        values = iter(float(x) for x in theta)
        new_gates: list[GateSpec] = []
        used = 0
        for gate in self.gates:
            if gate.is_parametric:
                try:
                    value = next(values)
                except StopIteration as exc:
                    raise ValueError("theta contains too few parameters") from exc
                new_gates.append(replace(gate, parameter=value))
                used += 1
            else:
                new_gates.append(gate)
        try:
            next(values)
        except StopIteration:
            return Genome(self.n_qubits, tuple(new_gates))
        raise ValueError(f"theta contains more than {used} parameters")

    def validate(
        self,
        *,
        max_depth: int,
        max_cnot: int,
        adjacent_only: bool = True,
    ) -> None:
        if self.n_qubits < 1:
            raise ValidationError("n_qubits must be positive")
        ids: set[str] = set()
        for gate in self.gates:
            if gate.gate_id in ids:
                raise ValidationError(f"duplicate gate_id: {gate.gate_id}")
            ids.add(gate.gate_id)
            if gate.type not in SUPPORTED_GATES:
                raise ValidationError(f"unsupported gate: {gate.type}")
            if gate.type in PARAMETRIC_GATES:
                if len(gate.qubits) != 1 or gate.parameter is None or not math.isfinite(gate.parameter):
                    raise ValidationError(f"invalid rotation gate: {gate}")
            elif gate.type == "cnot":
                if len(gate.qubits) != 2 or gate.parameter is not None:
                    raise ValidationError(f"invalid CNOT gate: {gate}")
                control, target = gate.qubits
                if control == target:
                    raise ValidationError("CNOT control and target must differ")
                if adjacent_only and abs(control - target) != 1:
                    raise ValidationError("only adjacent CNOTs are allowed")
            if any(q < 0 or q >= self.n_qubits for q in gate.qubits):
                raise ValidationError(f"qubit out of range: {gate.qubits}")
        if self.depth > max_depth:
            raise ValidationError(f"depth {self.depth} exceeds {max_depth}")
        if self.cnot_count > max_cnot:
            raise ValidationError(f"CNOT count {self.cnot_count} exceeds {max_cnot}")

    def canonical_hash(self) -> str:
        """Hash circuit structure; stable gate IDs and angles are intentionally excluded."""
        payload = [(g.type, g.qubits) for g in self.gates]
        raw = json.dumps([self.n_qubits, payload], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def parameter_hash(self) -> str:
        payload = [(g.gate_id, g.type, g.qubits, g.parameter) for g in self.gates]
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {"n_qubits": self.n_qubits, "gates": [gate.to_dict() for gate in self.gates]}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Genome":
        return cls(
            n_qubits=int(data["n_qubits"]),
            gates=tuple(GateSpec.from_dict(g) for g in data["gates"]),  # type: ignore[arg-type]
        )

    def to_qasm(self) -> str:
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.n_qubits}];"]
        for gate in self.gates:
            if gate.type in PARAMETRIC_GATES:
                lines.append(f"// gate_id: {gate.gate_id}")
                lines.append(f"{gate.type}({float(gate.parameter):.17g}) q[{gate.qubits[0]}];")
            else:
                lines.append(f"// gate_id: {gate.gate_id}")
                lines.append(f"cx q[{gate.qubits[0]}],q[{gate.qubits[1]}];")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    parent_id: str | None
    genome: Genome
    stage: str = "new"
    evaluation_id: str | None = None
    optimization_steps: int = 0
    metadata: dict[str, object] = field(default_factory=dict, compare=False)

    @classmethod
    def create(cls, genome: Genome, parent_id: str | None = None, stage: str = "new") -> "Candidate":
        return cls(new_id("c"), parent_id, genome, stage)

    @property
    def theta(self) -> tuple[float, ...]:
        return self.genome.theta

    def with_theta(self, theta: Sequence[float], *, stage: str | None = None) -> "Candidate":
        return replace(self, genome=self.genome.with_theta(theta), stage=stage or self.stage, evaluation_id=None)

    def child(
        self,
        genome: Genome,
        *,
        stage: str = "mutated",
        metadata: dict[str, object] | None = None,
        inherit_optimization_steps: bool = True,
    ) -> "Candidate":
        child = Candidate.create(genome, parent_id=self.candidate_id, stage=stage)._replace_metadata(metadata)
        if inherit_optimization_steps:
            child = replace(child, optimization_steps=self.optimization_steps)
        return child

    def _replace_metadata(self, metadata: dict[str, object] | None) -> "Candidate":
        return replace(self, metadata=metadata or {})

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "parent_id": self.parent_id,
            "genome": self.genome.to_dict(),
            "theta": list(self.theta),
            "stage": self.stage,
            "evaluation_id": self.evaluation_id,
            "optimization_steps": self.optimization_steps,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Candidate":
        return cls(
            candidate_id=str(data["candidate_id"]),
            parent_id=None if data.get("parent_id") is None else str(data["parent_id"]),
            genome=Genome.from_dict(data["genome"]),  # type: ignore[arg-type]
            stage=str(data.get("stage", "loaded")),
            evaluation_id=None if data.get("evaluation_id") is None else str(data["evaluation_id"]),
            optimization_steps=int(data.get("optimization_steps", 0)),
            metadata=dict(data.get("metadata", {})),  # type: ignore[arg-type]
        )


def parameter_map(gates: Iterable[GateSpec]) -> dict[str, float]:
    return {gate.gate_id: float(gate.parameter) for gate in gates if gate.is_parametric}

