"""Shared test doubles. The stub detector replaces ultralytics YOLO: it returns at once,
records each call, and needs no weights, torch or GPU."""


class StubResult:
    """Stands in for ultralytics Results: serialized like Results.to_json()."""

    def __init__(self, payload="[]"):
        self._payload = payload

    def to_json(self):
        return self._payload


class StubModel:
    def __init__(self, fail=False, result_json="[]"):
        self.calls = []  # (image, kwargs) per predict call, warmup included
        self.results = []  # the result object returned by each call
        self.fail = fail
        self.result_json = result_json

    def predict(self, image, **kwargs):
        if self.fail:
            raise RuntimeError("stub failure")
        self.calls.append((image, kwargs))
        result = StubResult(self.result_json)
        self.results.append(result)
        return [result]
