from src.intervals import merge_intervals, subtract_interval


def test_merge_empty() -> None:
    assert merge_intervals([]) == []


def test_merge_disjoint_sorted() -> None:
    assert merge_intervals([(1, 3), (5, 8)]) == [(1, 3), (5, 8)]


def test_merge_simple_overlap() -> None:
    assert merge_intervals([(1, 4), (3, 6)]) == [(1, 6)]


def test_subtract_disjoint_and_full_cover() -> None:
    assert subtract_interval([(1, 4), (10, 12)], (5, 9)) == [(1, 4), (10, 12)]
    assert subtract_interval([(2, 6)], (1, 10)) == []


def test_subtract_left_and_right_overlap() -> None:
    assert subtract_interval([(2, 8)], (0, 4)) == [(4, 8)]
    assert subtract_interval([(2, 8)], (6, 10)) == [(2, 6)]


def test_merge_unsorted_and_contained() -> None:
    assert merge_intervals([(10, 12), (1, 10), (2, 5)]) == [(1, 12)]


def test_merge_adjacent_intervals() -> None:
    assert merge_intervals([(1, 3), (3, 5), (5, 7)]) == [(1, 7)]


def test_subtract_splits_interval_in_middle() -> None:
    assert subtract_interval([(1, 10)], (4, 6)) == [(1, 4), (6, 10)]
