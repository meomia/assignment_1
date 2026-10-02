"""Custom transformers for wind direction.

Kept in a separate module (not in script.py) so that pickled pipelines can be
loaded again when the model is served: MLflow ships this file with the model
via `code_paths`.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Compass direction -> degrees the wind is blowing FROM
DIR_MAP = {
    'N': 0.0,   'NNE': 22.5,  'NE': 45.0,   'ENE': 67.5,
    'E': 90.0,  'ESE': 112.5, 'SE': 135.0,  'SSE': 157.5,
    'S': 180.0, 'SSW': 202.5, 'SW': 225.0,  'WSW': 247.5,
    'W': 270.0, 'WNW': 292.5, 'NW': 315.0,  'NNW': 337.5
}


class RadiansWindEncoder(BaseEstimator, TransformerMixin):
    """Replace wind_dir with a single angle in radians."""
    def fit(self, X, y=None): return self
    def __sklearn_is_fitted__(self): return True  # stateless, nothing to learn

    def transform(self, X):
        X_out = X.copy()
        X_out['wind_radians'] = np.radians(X_out['wind_dir'].map(DIR_MAP))
        return X_out.drop(columns=['wind_dir'])


class VectorWindEncoder(BaseEstimator, TransformerMixin):
    """Replace wind_dir with the (u, v) wind vector components."""
    def fit(self, X, y=None): return self
    def __sklearn_is_fitted__(self): return True  # stateless, nothing to learn

    def transform(self, X):
        X_out = X.copy()
        rad = np.radians(X_out['wind_dir'].map(DIR_MAP))
        v = X_out['wind_speed']
        X_out['wind_u'] = -v * np.sin(rad)
        X_out['wind_v'] = -v * np.cos(rad)
        return X_out.drop(columns=['wind_dir'])
