from __future__ import annotations

from pathlib import Path

import pytest
from arena_robots.caps import FallLimits, MobileSpec

_LIMITS = {"min_height": 0.5, "max_roll": 0.8, "max_pitch": 0.6}


def _mobile(raw: dict[str, object]) -> MobileSpec:
    return MobileSpec(path=Path("caps.yaml"), raw=raw)


def test_a_mobile_section_reads_its_fall_limits():
    assert _mobile({"fall": dict(_LIMITS)}).fall == FallLimits(**_LIMITS)


def test_a_mobile_section_without_fall_limits_has_none():
    assert _mobile({}).fall is None


@pytest.mark.parametrize("missing", sorted(_LIMITS))
def test_fall_limits_need_every_limit(missing: str):
    raw = {key: value for key, value in _LIMITS.items() if key != missing}
    with pytest.raises(ValueError, match=missing):
        _mobile({"fall": raw}).fall


def test_fall_limits_reject_an_unknown_key():
    with pytest.raises(ValueError, match="max_yaw"):
        _mobile({"fall": {**_LIMITS, "max_yaw": 1.0}}).fall


@pytest.mark.parametrize(("key", "value"), [("min_height", 0.0), ("max_roll", -0.1), ("max_pitch", 4.0), ("max_roll", True)])
def test_fall_limits_reject_a_limit_out_of_range(key: str, value: object):
    with pytest.raises(ValueError, match=key):
        _mobile({"fall": {**_LIMITS, key: value}}).fall
