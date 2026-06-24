"""Engine Protocol + config-schema primitives.

Every pipeline stage (transcribe / align / diarize / shot-detect / face / ...) is a
swappable engine behind this Protocol. An engine declares its run options as a list of
`Field`s; the frontend renders the Stage Inspector (model picker + options panel)
directly from that schema (roadmap §3.1). Phase 0 ships only fake engines (no model
downloads); real engines land per phase honoring the same contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Field:
    key: str
    label: str
    type: str  # "int" | "float" | "str" | "bool" | "enum"
    default: Any
    options: list | None = None
    min: float | None = None
    max: float | None = None
    help: str | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@runtime_checkable
class Engine(Protocol):
    id: str          # unique engine id, e.g. "fake-asr"
    stage: str       # stage this engine implements, e.g. "transcribe"
    label: str       # human label for the picker
    inputs: list     # upstream stage names whose active output this engine consumes

    def config_schema(self) -> list[Field]: ...

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        """Return an output payload: {"kind": str, "items": [ {"id","type",...}, ... ]}.

        `inputs` maps each upstream stage name to that stage's active output payload.
        `ctx` provides `report(detail, progress)` and `check_cancel()`.
        """
        ...


def coerce(field_def: Field, value: Any) -> Any:
    """Coerce a raw config value to the field's declared type, falling back to default."""
    if value is None:
        return field_def.default
    try:
        if field_def.type == "int":
            return int(value)
        if field_def.type == "float":
            return float(value)
        if field_def.type == "bool":
            return bool(value)
        if field_def.type in ("str", "enum"):
            return str(value)
    except (TypeError, ValueError):
        return field_def.default
    return value
