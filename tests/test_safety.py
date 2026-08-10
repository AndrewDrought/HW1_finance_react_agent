"""Unit tests для safety.py."""

import time

from safety import LoopDetector, timeout_exceeded


def test_loop_detector_triggers_on_third_identical_call():
    detector = LoopDetector(max_repeats=3)
    history = []
    sig = detector.signature("tool", {"x": 1})
    assert detector.is_loop(history, sig) is False
    history.append(sig)
    assert detector.is_loop(history, sig) is False
    history.append(sig)
    assert detector.is_loop(history, sig) is True


def test_timeout_exceeded():
    started = time.monotonic() - 0.01
    assert timeout_exceeded(started, 0.001) is True
