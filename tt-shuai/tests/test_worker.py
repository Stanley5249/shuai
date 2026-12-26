"""Training command correlation without opening a TT device."""

from unittest.mock import Mock, patch

from tt_shuai.worker import _WorkerState


def test_flight_context_is_removed_before_execution():
    worker = Mock(spec=_WorkerState)
    worker._execute.return_value = "done 1.25"
    command = ["step", "0.001", "0.5", "0.995"]
    with patch("tt_shuai.worker.flight_span") as span:
        reply = _WorkerState.dispatch(worker, [*command, "@", "abcd", "2", "7", "193"])
        span.assert_called_once_with("shuai.step", 7, 193, 2, text="abcd")
    worker._execute.assert_called_once_with(command)
    assert reply == "done 1.25"


def test_untagged_commands_and_paths_pass_through():
    worker = Mock(spec=_WorkerState)
    with patch("tt_shuai.worker.flight_span") as span:
        for line in ["answer", "learn", "step 1 2 3", "save_checkpoint @ a b c d"]:
            _WorkerState.dispatch(worker, line.split())
            worker._execute.assert_called_with(line.split())
        span.assert_not_called()
