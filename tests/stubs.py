"""Shared test doubles. The stub detector replaces ultralytics YOLO: it returns at once,
records each call, and needs no weights, torch or GPU."""


class FakeBoxes:
    """Stands in for ultralytics Boxes: parallel lists, one entry per box."""

    def __init__(self, xyxy=(), conf=(), cls=()):
        self.xyxy = [list(b) for b in xyxy]
        self.conf = list(conf)
        self.cls = list(cls)


class StubResult:
    """Stands in for ultralytics Results: to_json(), boxes, names and the input image."""

    def __init__(self, payload="[]", orig_img=None, boxes=None, names=None):
        self._payload = payload
        self.orig_img = orig_img
        self.boxes = boxes if boxes is not None else FakeBoxes()
        self.names = names or {}

    def to_json(self):
        return self._payload


class StubModel:
    def __init__(self, fail=False, result_json="[]", boxes=None, names=None):
        self.calls = []  # (image, kwargs) per predict call, warmup included
        self.results = []  # the result object returned by each call
        self.fail = fail
        self.result_json = result_json
        self.boxes = boxes
        self.names = names

    def predict(self, image, **kwargs):
        if self.fail:
            raise RuntimeError("stub failure")
        self.calls.append((image, kwargs))
        result = StubResult(self.result_json, orig_img=image, boxes=self.boxes, names=self.names)
        self.results.append(result)
        return [result]
