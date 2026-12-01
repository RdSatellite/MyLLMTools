import pytest

from sgllm.agent.loop import ReactContext, get_cancel_hooks
from sgllm.agent.loop.cancel import Cancelled, cancel_if_not_running
from sgllm.agent.loop.hooks import BeforeDecide, BeforeExec, BeforeRound
from tests.agent.helpers import ScriptedLLM


def test_cancelled_is_base_exception():
    assert issubclass(Cancelled, BaseException)
    assert not issubclass(Cancelled, Exception)


def test_cancel_if_not_running():
    ctx = ReactContext.default(ScriptedLLM([]), [])

    cancel_if_not_running(ctx)

    ctx.running = False
    with pytest.raises(Cancelled):
        cancel_if_not_running(ctx)


def test_get_cancel_hooks():
    hooks = get_cancel_hooks()

    assert [type(hook) for hook in hooks] == [
        BeforeRound,
        BeforeDecide,
        BeforeExec,
    ]
    assert all(hook.priority == 4 for hook in hooks)
