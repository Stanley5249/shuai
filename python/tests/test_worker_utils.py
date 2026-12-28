"""Unit tests for worker waiter error propagation and diagnostics clamping (no device required)."""

from __future__ import annotations

import math
from types import SimpleNamespace
import pytest

from tt_shuai import diagnostics, worker


def test_waiter_propagates_background_errors_instead_of_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_event: object) -> None:
        raise ValueError("synthetic sync failure")

    monkeypatch.setattr(worker.ttnn, "event_synchronize", boom)
    waiter = worker._Waiter()
    waiter.add(object())
    with pytest.raises(RuntimeError, match="background stream waiter failed"):
        waiter.drain()
    with pytest.raises(RuntimeError, match="background stream waiter failed"):
        waiter.close()


def test_diagnostics_clamps_negative_fp_noise_and_frees_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    freed: list[object] = []

    class FakeScalar:
        def __init__(self, value: float) -> None:
            self._value = value

        def float(self) -> FakeScalar:
            return self

        def item(self) -> float:
            return self._value

    monkeypatch.setattr(diagnostics, "first", lambda tensor: tensor)
    monkeypatch.setattr(diagnostics, "free", lambda *tensors: freed.extend(tensors))

    class FakeSlice:
        def __getitem__(self, _idx: object) -> FakeSlice:
            return self

    monkeypatch.setattr(
        diagnostics.ttnn, "multiply", lambda a, b, dtype=None: FakeScalar(-1e-9)
    )
    monkeypatch.setattr(
        diagnostics.ttnn, "sum", lambda x, compute_kernel_config=None: x
    )
    monkeypatch.setattr(diagnostics.ttnn, "max", lambda x: FakeScalar(0.5))
    monkeypatch.setattr(diagnostics.ttnn, "abs", lambda x: x)
    monkeypatch.setattr(diagnostics.ttnn, "eq", lambda x, v: FakeScalar(0.0))
    monkeypatch.setattr(diagnostics.ttnn, "typecast", lambda x, dtype: x)
    monkeypatch.setattr(diagnostics.ttnn, "subtract", lambda a, b: FakeScalar(-1e-9))

    entry = SimpleNamespace(
        name="w0",
        group_index=0,
        tile_start=0,
        tile_end=1,
        rows=32,
        columns=32,
        col_tiles=1,
    )
    group = SimpleNamespace(tile_start=0)
    layout = SimpleNamespace(entries=[entry], groups=[group])

    samples = diagnostics.matrix_statistics(
        layout,  # type: ignore[arg-type]
        [FakeSlice()],  # type: ignore[list-item]
        FakeSlice(),  # type: ignore[arg-type]
        FakeSlice(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
    )
    assert len(samples) == 1
    assert samples[0]["gradient_l2"] == 0.0
    assert not math.isnan(samples[0]["gradient_l2"])
    assert len(freed) == 5
