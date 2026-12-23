"""ensy.compare checks every number and every key, whatever the result kind."""
from ensy.compare import summarise, walk


def _res(v, extra=None):
    r = {"dataset_hash": "h", "environment": {"x": 1}, "created_utc": "t",
         "configs": [{"model": "m", "algorithm": "a", "curves": [{"K": 10, "Q_NX": v}]}]}
    if extra:
        r.update(extra)
    return r


def test_identical_files_have_no_difference():
    rows, structural, worst = summarise(_res(0.5), _res(0.5))
    assert worst == 0.0 and not structural


def test_numeric_difference_found_at_its_path():
    rows, structural, worst = summarise(_res(0.5), _res(0.5 + 1e-4))
    assert abs(worst - 1e-4) < 1e-12 and rows[0]["entry"] == "m/a"


def test_metadata_ignored_but_structure_checked():
    a, b = _res(0.5), _res(0.5, {"pairs": []})
    b["environment"] = {"y": 2}
    _, structural, _ = summarise(a, b)
    assert structural == ["pairs"]
    assert walk({"s": "x"}, {"s": "y"}) == [(("s",), None)]
