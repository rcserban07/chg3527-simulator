import pytest
from constants import SCHEDULE_40_ID, SCHEDULE_40_ID_IN


def test_schedule_40_2_inch_in_metres():
    """NPS 2 Schedule 40 has an inner diameter of 52.5 mm."""
    assert SCHEDULE_40_ID[2] * 1000 == pytest.approx(52.5, rel=1e-3)


def test_schedule_40_same_sizes_in_both_tables():
    """The metre table has exactly the same NPS keys as the inch table."""
    assert SCHEDULE_40_ID.keys() == SCHEDULE_40_ID_IN.keys()


def test_schedule_40_ids_increase_with_size():
    """Larger nominal sizes have larger inner diameters (catches typos in the table)."""
    diameters = [SCHEDULE_40_ID[n] for n in sorted(SCHEDULE_40_ID)]
    for i in range(len(diameters) - 1):
        assert diameters[i] < diameters[i + 1]
