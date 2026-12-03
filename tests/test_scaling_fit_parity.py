"""CellPatcher's group parameters equal preprocessing's run-level fit (Spec ADR 0012 T2, FP2).

preprocessing's ``fit_scaling`` is the one run-level scaling fit; CellPatcher's ``group_parameters``
and its patches' parameters come from normalization's ``scope_groups`` and ``fit`` per group, the
same arithmetic, so the two give the same bits for every method, scope and ``per_time_point``.
"""

import numpy as np
import pytest

from tests.helpers import write_tiff
from tests.test_normalization import IMAGES, _config, _preprocess

pytestmark = pytest.mark.filterwarnings("ignore::cellpatcher.normalization.NormalizationWarning")


@pytest.fixture
def experiment(tmp_path):
    """test_normalization's experiment: two channels, two time points, three images."""
    root = tmp_path / "experiment"
    rng = np.random.default_rng(0)
    for index, path in enumerate(IMAGES):
        stack = rng.integers(0, 100, (2, 2, 16, 16), dtype=np.uint8)  # T, C, Y, X
        stack[:, 1] += 100 + 20 * index
        write_tiff(root / path, stack, "TCYX")
    return root, None, _preprocess(root, tmp_path / "preprocessing", "TCYX")


@pytest.mark.parametrize("per_time_point", [False, True])
@pytest.mark.parametrize("scope", ["biological_repeat", "fov"])
@pytest.mark.parametrize("method", ["percentile", "minmax", "zscore", "robust_zscore"])
def test_group_parameters_equal_preprocessings_run_level_fit(experiment, method, scope, per_time_point):
    # Spec ADR 0012 T2 (FP2): preprocessing's fit_scaling, the one run-level fit, gives CellPatcher's
    # group parameters bit for bit (normalization's scope_groups and fit per group on both routes).
    from morphobricks_preprocessing import fit_scaling

    from cellpatcher.normalization import fit_settings, group_parameters
    from cellpatcher.run_open import load_plane_statistics

    _, _, csv_path = experiment
    config = _config(csv_path, scope=scope, method=method, per_time_point=per_time_point)
    rows = group_parameters(config)
    inputs = load_plane_statistics(csv_path).inputs
    fitted = fit_scaling(inputs, fit_settings(config.normalization), ["C0", "C1"])
    found = []
    for name, group in fitted.groups.items():
        for index, channel in enumerate(group.parameters.channels):
            t = int(name.rsplit("::t=", 1)[1]) if per_time_point else None
            found.append(
                {
                    "group": name,
                    "channel": channel,
                    "t": t,
                    "planes": group.n_planes,
                    "offset": group.parameters.offset[index],
                    "scale": group.parameters.scale[index],
                    "exact": group.parameters.exact,
                }
            )
    assert rows == found
    assert len(rows) == (2 if scope == "biological_repeat" else 6) * (2 if per_time_point else 1)
