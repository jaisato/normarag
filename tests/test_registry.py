"""Tests de idempotencia del registro de ingesta (SQLite en fichero temporal)."""

from __future__ import annotations

from pathlib import Path

from normarag.ingestion.registry import IngestionRegistry


def _registry(tmp_path: Path) -> IngestionRegistry:
    return IngestionRegistry(f"sqlite:///{tmp_path / 'registro.db'}")


def test_flujo_idempotente(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    doc_id, sha = "BOE-A-2026-12345", "f" * 64

    assert registry.should_process(doc_id, sha) is True  # nuevo
    registry.register_pending(doc_id, source="boe", sha256=sha, title="Ley 5/2026")
    assert registry.should_process(doc_id, sha) is True  # pendiente, no terminado

    registry.mark_processed(doc_id)
    assert registry.should_process(doc_id, sha) is False  # ya procesado, mismo hash
    assert registry.should_process(doc_id, "0" * 64) is True  # consolidación: hash nuevo


def test_error_permite_reproceso(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    doc_id, sha = "BOE-A-2026-77777", "a" * 64
    registry.register_pending(doc_id, source="boe", sha256=sha)
    registry.mark_error(doc_id, "fallo de parsing")
    assert registry.should_process(doc_id, sha) is True
    counts = registry.counts_by_status()
    assert counts.get("error") == 1
