"""Small shared output and validation helpers for experiment runners.

The concrete experiment loops own match state.  Importing this module does not
initialize providers, load optional SDKs, or download models.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
from typing import Any, Mapping, Sequence


class ActionValidationError(ValueError):
    """A scripted strategy or backend returned an unoffered action."""


def validate_action(action: Any, options: Sequence[Any]) -> Any:
    """Require an exact offered action; never guess a label from prose.

    LLM adapters parse responses before calling this boundary.  Scripted
    strategies are subject to the same exact check; whitespace around a string
    label is harmless and is stripped.
    """
    if isinstance(action, str):
        action = action.strip()
    if action not in options:
        raise ActionValidationError("decision action is not one of the offered options")
    return action


@dataclass
class RunWriter:
    """Fresh-run artifacts with atomic manifest updates and flushed JSONL.

    ``create`` always allocates a new child under root using atomic mkdir.  A
    caller cannot accidentally overwrite shipped experiment data or an earlier
    run, including when concurrent processes choose the same run identifier.
    Only explicitly selected, non-secret configuration belongs in a manifest.
    """
    root: Path
    run_dir: Path
    manifest: dict[str, Any]
    diagnostics_path: Path
    matches_path: Path

    @classmethod
    def create(
        cls,
        root: str | os.PathLike[str],
        *,
        manifest: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> "RunWriter":
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        if run_id is not None and (Path(run_id).name != run_id or run_id in {"", ".", ".."}):
            raise ValueError("run_id must be a single nonempty path component")
        prefix = "run-" + (run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        for attempt in range(100):
            name = prefix if attempt == 0 else prefix + "-" + secrets.token_hex(3)
            candidate = root_path / name
            try:
                candidate.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError("cannot allocate a fresh run directory")
        base = dict(manifest or {})
        base.update(
            schema_version=1,
            status="running",
            created_at=datetime.now(timezone.utc).isoformat(),
            run_dir=str(candidate),
        )
        result = cls(root_path, candidate, base, candidate / "diagnostics.jsonl", candidate / "matches.jsonl")
        result.diagnostics_path.touch()
        result.matches_path.touch()
        result.write_manifest()
        return result

    def write_manifest(self) -> Path:
        path = self.run_dir / "manifest.json"
        temporary = path.with_name(".%s.%s.tmp" % (path.name, secrets.token_hex(4)))
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(_json_safe(self.manifest), handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def update(self, **values: Any) -> None:
        self.manifest.update(values)
        self.write_manifest()

    def diagnostic(self, row: Mapping[str, Any]) -> None:
        """Append one call's metadata, omitting response/reasoning text.

        Callers should record successes and failures separately and include the
        requested/served model, usage, stop reason, and fallback indicator.
        """
        _append_jsonl(self.diagnostics_path, _without_response_text(row))

    def match(self, row: Mapping[str, Any]) -> None:
        _append_jsonl(self.matches_path, row)

    def close(self, *, status: str = "completed", **values: Any) -> None:
        self.update(status=status, finished_at=datetime.now(timezone.utc).isoformat(), **values)


def _without_response_text(value: Any) -> Any:
    if isinstance(value, Mapping):
        excluded = {"thinking", "reasoning", "reasoning_content", "text", "raw_text", "raw_response"}
        return {str(key): _without_response_text(item) for key, item in value.items() if str(key).lower() not in excluded}
    if isinstance(value, (list, tuple)):
        return [_without_response_text(item) for item in value]
    return value


def _json_safe(value: Any) -> Any:
    """Normalize output and omit credentials, preserving config settings."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        excluded = {"api_key", "authorization", "password", "secret", "auth_token", "access_token"}
        return {str(key): _json_safe(item) for key, item in value.items() if str(key).lower() not in excluded}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    raise TypeError("unsupported output value type: %s" % type(value).__name__)


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    payload = json.dumps(_json_safe(row), sort_keys=True, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload + "\n")
        handle.flush()


__all__ = ["ActionValidationError", "RunWriter", "validate_action"]
