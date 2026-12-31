"""Test-only graph replay contracts shared by worker simulations."""

import pytest


@pytest.fixture
def guard_replay_buffers():
    def bind(graph, runner, *names):
        def layout(name):
            value = getattr(runner, name)
            tensors = value if isinstance(value, list | tuple) else (value,)
            return tuple(
                (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
                for t in tensors
            )

        captured = {name: layout(name) for name in names}

        def check():
            for name, expected in captured.items():
                assert layout(name) == expected, (
                    f"[XEngine-Graph-01] {name} changed after capture "
                    "| replay uses captured addresses and layouts "
                    "| Fix: update the original buffer in place or recapture the graph."
                )

        graph.replay.side_effect = check

    return bind
