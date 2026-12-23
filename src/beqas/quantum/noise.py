"""Hardware-agnostic noise settings for finite-shot sampling.

The values are strengths in ``[0, 1]``.  They are deliberately independent of
any device calibration file: the simulator applies the channels locally after
each gate, then applies readout flips once at the end.  Search code still sees
only classical counts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class NoiseModel:
    """Synthetic local noise model used by the DeepQuantum backend."""

    depolarizing: float = 0.0
    amplitude_damping: float = 0.0
    phase_damping: float = 0.0
    readout_error: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("depolarizing", self.depolarizing),
            ("amplitude_damping", self.amplitude_damping),
            ("phase_damping", self.phase_damping),
            ("readout_error", self.readout_error),
        ):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

    @property
    def is_ideal(self) -> bool:
        return not any((self.depolarizing, self.amplitude_damping, self.phase_damping, self.readout_error))

    def as_dict(self) -> dict[str, float]:
        return {
            "depolarizing": float(self.depolarizing),
            "amplitude_damping": float(self.amplitude_damping),
            "phase_damping": float(self.phase_damping),
            "readout_error": float(self.readout_error),
        }

    @classmethod
    def from_id(cls, value: str) -> "NoiseModel":
        """Parse ``ideal`` or comma-separated ``name=value`` pairs.

        Accepted names are the field names plus the short aliases
        ``amp_damp``, ``phase_damp`` and ``readout``.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError("noise_id must be a non-empty string")
        text = value.strip().lower()
        if text == "ideal":
            return cls()
        allowed = {
            "depolarizing": "depolarizing",
            "depolarising": "depolarizing",
            "amplitude_damping": "amplitude_damping",
            "amp_damp": "amplitude_damping",
            "phase_damping": "phase_damping",
            "phase_damp": "phase_damping",
            "readout": "readout_error",
            "readout_error": "readout_error",
        }
        values: dict[str, float] = {}
        for item in text.split(","):
            item = item.strip()
            if not item or "=" not in item:
                raise ValueError(f"invalid noise item: {item!r}")
            name, raw = (part.strip() for part in item.split("=", 1))
            key = allowed.get(name)
            if key is None:
                raise ValueError(f"unknown noise parameter: {name}")
            if key in values:
                raise ValueError(f"duplicate noise parameter: {key}")
            try:
                number = float(raw)
            except ValueError as exc:
                raise ValueError(f"invalid noise strength for {name}: {raw}") from exc
            values[key] = number
        return cls(**values)

    def label(self) -> str:
        if self.is_ideal:
            return "ideal"
        return ",".join(f"{name}={value:g}" for name, value in self.as_dict().items() if value)

    def channel_angle(self, strength: float) -> float:
        """DeepQuantum channels take theta with probability ``sin(theta)^2``."""
        return math.asin(math.sqrt(min(1.0, max(0.0, float(strength)))))
