import pytest

from cellpatcher.axes import axis_index, normalize_axes, require_spatial_axes


def test_normalize_axes_uppercasses_axes():
    assert normalize_axes(" yx ") == "YX"


def test_normalize_axes_rejects_duplicate_axes():
    with pytest.raises(ValueError):
        normalize_axes("YYX")


def test_normalize_axes_rejects_unsupported_axes():
    with pytest.raises(ValueError):
        normalize_axes("AB")


def test_normalize_axes_validates_ndim():
    with pytest.raises(ValueError):
        normalize_axes("YX", ndim=3)


def test_axis_index_returns_expected_index():
    assert axis_index("TCYX", "Y") == 2


def test_axis_index_returns_none_for_missing_axis():
    assert axis_index("YX", "C") is None


def test_require_spatial_axes_returns_indices():
    assert require_spatial_axes("CYX") == (1, 2)


def test_require_spatial_axes_rejects_missing_spatial_axes():
    with pytest.raises(ValueError):
        require_spatial_axes("TCZ")


# ---------------------------------------------------------------------------
# Additional axes edge cases
# ---------------------------------------------------------------------------

def test_normalize_axes_rejects_non_string():
    with pytest.raises(ValueError, match="axes must be a string"):
        normalize_axes(["Y", "X"])


def test_axis_index_rejects_multi_char_axis():
    with pytest.raises(ValueError, match="single character"):
        axis_index("YX", "YX")


def test_axis_index_rejects_invalid_axis_char():
    with pytest.raises(ValueError, match="one of T, C, Z, Y, X"):
        axis_index("YX", "A")
