"""Unit tests for worker waiter error propagation and diagnostics clamping (no device required)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from tt_shuai import diagnostics, worker

# `FakeScalar.float` hides the type of that name inside the class.
Number = float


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
        def __init__(self, value: Number) -> None:
            self._value = value

        def float(self) -> FakeScalar:
            return self

        def item(self) -> Number:
            return self._value

    class FakeSlice:
        def __getitem__(self, _idx: object) -> FakeSlice:
            return self

    def noise(*_args: object, **_options: object) -> FakeScalar:
        return FakeScalar(-1e-9)

    def same(tensor: object, *_args: object, **_options: object) -> object:
        return tensor

    def free(*tensors: object) -> None:
        freed.extend(tensors)

    def largest(_tensor: object) -> FakeScalar:
        return FakeScalar(0.5)

    def equal(*_args: object) -> FakeScalar:
        return FakeScalar(0.0)

    monkeypatch.setattr(diagnostics, "first", same)
    monkeypatch.setattr(diagnostics, "free", free)
    for name, fake in {
        "multiply": noise,
        "subtract": noise,
        "sum": same,
        "abs": same,
        "typecast": same,
        "max": largest,
        "eq": equal,
    }.items():
        monkeypatch.setattr(diagnostics.ttnn, name, fake)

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
