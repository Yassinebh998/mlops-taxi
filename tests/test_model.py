import numpy as np
from xgboost import XGBRegressor


def test_model_learns_signal():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 20, size=(500, 1))
    y = 3 * X[:, 0] + rng.normal(0, 0.5, 500)
    model = XGBRegressor(n_estimators=50, max_depth=3).fit(X, y)
    pred = model.predict(X[:10])
    assert pred.shape == (10,)
    assert np.corrcoef(pred, y[:10])[0, 1] > 0.9