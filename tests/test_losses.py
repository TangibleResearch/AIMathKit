import numpy as np

from aimathkit import mean_absolute_error, mean_squared_error


def test_mse_and_mae():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 4.0, 2.0]
    assert np.isclose(mean_squared_error(y_true, y_pred), 5.0 / 3.0)
    assert np.isclose(mean_absolute_error(y_true, y_pred), 1.0)
