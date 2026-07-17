import numpy as np

from tools._geometry import project_points


def test_project_points_handles_invalid_depth() -> None:
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    points = np.array([[0.1, 0.2, 1.0], [0.0, 0.0, -1.0]])
    uv, valid = project_points(points, K)
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(uv[0], [60.0, 60.0])
    assert np.isnan(uv[1]).all()
