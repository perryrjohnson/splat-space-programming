"""Strict render-budget accounting for Splat-Space Programming experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


class RenderBudgetExceeded(RuntimeError):
    """Raised when an agent attempts to render beyond its configured budget."""


@dataclass(frozen=True)
class RenderRecord:
    """Immutable audit record of one budgeted render returned to the agent."""

    render_index: int
    tag: str
    height: int
    width: int
    n_splats: int
    scene_sha256: str
    image_path: str | None
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RenderBudget:
    """Enforces and records a strict maximum number of renders for one run."""

    def __init__(self, max_renders: int) -> None:
        if max_renders < 0:
            raise ValueError(f"max_renders must be >= 0, got {max_renders}")
        self._max_renders = int(max_renders)
        self._records: list[RenderRecord] = []

    @property
    def max_renders(self) -> int:
        return self._max_renders

    @property
    def used(self) -> int:
        return len(self._records)

    @property
    def remaining(self) -> int:
        return self._max_renders - len(self._records)

    @property
    def records(self) -> tuple[RenderRecord, ...]:
        return tuple(self._records)

    def consume(
        self,
        *,
        tag: str,
        height: int,
        width: int,
        n_splats: int,
        scene_sha256: str,
        image_path: str | None = None,
    ) -> RenderRecord:
        """Consume one render credit or raise RenderBudgetExceeded."""
        if self.used >= self._max_renders:
            raise RenderBudgetExceeded(
                f"Render budget exhausted ({self.used}/{self._max_renders} renders used)."
            )
        record = RenderRecord(
            render_index=self.used + 1,
            tag=tag,
            height=int(height),
            width=int(width),
            n_splats=int(n_splats),
            scene_sha256=scene_sha256,
            image_path=image_path,
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        self._records.append(record)
        return record

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_renders": self.max_renders,
            "used": self.used,
            "remaining": self.remaining,
            "records": [r.to_dict() for r in self._records],
        }
