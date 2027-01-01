"""请求内追踪。只传执行元数据，禁止把提示词、原文或异常正文传给 span。"""

from contextlib import contextmanager
from contextvars import ContextVar
from secrets import token_hex
from time import perf_counter_ns, time_ns

_current = ContextVar("techscout_trace", default=None)
_parent = ContextVar("techscout_span", default=None)


class Trace:
    def __init__(self, operation):
        self.id = token_hex(16)
        self.operation = operation
        self.epoch_ns = time_ns()
        self.start = perf_counter_ns()
        self.steps = []
        self.route = None

    @contextmanager
    def capture(self):
        token = _current.set(self)
        parent = _parent.set(None)
        try:
            with span(self.operation, "chain") as self.root:
                yield self
        finally:
            _parent.reset(parent)
            _current.reset(token)


@contextmanager
def span(name, kind="span", **metrics):
    """每个并行子任务继承自己的父节点，共享本次请求的记录。"""
    trace = _current.get()
    if trace is None:
        yield {}
        return

    start = perf_counter_ns()
    step = dict(id=token_hex(8), parent=_parent.get(), name=name, kind=kind,
                start_ms=round((start - trace.start) / 1e6, 3), **metrics)
    token = _parent.set(step["id"])
    try:
        yield step
    except BaseException as exc:
        cause = exc.__cause__ or exc
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        step["error"] = type(cause).__name__
        raise
    finally:
        step["duration_ms"] = round((perf_counter_ns() - start) / 1e6, 3)
        trace.steps.append(step)
        _parent.reset(token)


def record_usage(step, usage):
    """只统计供应商实际返回的用量，缺失时保持未知。"""
    def count(*keys):
        for key in keys:
            value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
            if type(value) is int and 0 <= value < 2**53:
                return value
        return None

    inputs = count("prompt_tokens", "input_tokens")
    outputs = count("completion_tokens", "output_tokens")
    total = count("total_tokens")
    if step.get("kind") == "embedding" or step.get("name") == "rerank":
        inputs = inputs if inputs is not None else total
        outputs = 0
    if inputs is not None and outputs is not None:
        step.update(input_tokens=inputs, output_tokens=outputs, tokens=inputs + outputs)
    elif total is not None:
        step["tokens"] = total


def set_route(route):
    trace = _current.get()
    if trace is not None:
        trace.route = route
