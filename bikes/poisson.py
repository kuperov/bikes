import pandas as pd
import patsy
import numpy as np
import pymc as pm
from scipy.special import logsumexp
from scipy.stats import poisson
import arviz as az
import xarray as xr
from .partial import PartialPooledModel


class PartialPooledPoissonModel(PartialPooledModel):
    """Model for Poisson regression with grouped partial pooling.
    """
    predict_variables = ["lambda"]

    def _make_within_sample_model(self, subset):
        """Construct within-sample model. Takes data as parameter to enable CV."""
        # NOTE: these need to be passed to patsy together to get the same spline basis
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        _y = self._y.loc[subset,:]

        loc_id, settings = cases.setting.factorize()
        covariates = _X.columns.tolist()
        coords = dict(
            obs_id = cases.id.tolist(),
            setting = settings,
            covariate = covariates,
        )

        with pm.Model(coords=coords) as grouped_partialpooled_model:
            n, k = _X.shape
            X = pm.Data("X", _X, dims=("obs_id", "covariate"))
            y = pm.Data("y", _y.to_numpy().squeeze(), dims="obs_id")

            alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.Exponential("sigma_gamma", lam=0.1)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')

            loglambda = alpha + gamma[loc_id] + X @ beta

            lambda_ = pm.Deterministic("lambda", pm.math.exp(loglambda))
            survey_rides = pm.Poisson(self.target_variable, mu=lambda_, observed=y, dims="obs_id")

        return grouped_partialpooled_model

    def _make_oos_unknown_settings_model(self, subset):
        """Fit the unknown settings model for the given data subset."""
        cases = self.cases.loc[subset]
        unknown_setting_loc_id, unknown_settings = cases.setting.factorize()
        _X = self._X.loc[subset,:]
        imputed_coords = dict(
            obs_id = cases['id'].tolist(),
            sampled_setting = unknown_settings,
            covariate = _X.columns.tolist(),
        )
        with pm.Model(coords=imputed_coords) as imputed_grouped_partialpooled_model:
            n, k = _X.shape
            X = pm.Data("X", _X, dims=("obs_id", "covariate"))

            alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.Exponential("sigma_gamma", lam=0.1)
            gamma = pm.Normal("unknown_gamma", mu=0, sigma=sigma_gamma, shape=len(unknown_settings), dims='sampled_setting')

            loglambda = alpha + gamma[unknown_setting_loc_id] + X @ beta
            lambda_ = pm.Deterministic("lambda", pm.math.exp(loglambda))
            survey_rides = pm.Poisson(self.target_variable, mu=lambda_, dims="obs_id")
        return imputed_grouped_partialpooled_model

    def _make_oos_known_settings_model(self, subset):
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        with_setting_loc_id, settings = cases.setting.factorize()
        imputed_coords = {
            'obs_id': cases['id'].tolist(),
            'setting': settings,
            'covariate': _X.columns.tolist(),
            'loc_id': settings
        }
        with pm.Model(coords=imputed_coords) as known_grouped_partialpooled_model:
            n, k = _X.shape
            X = pm.Data("X", _X, dims=("obs_id", "covariate"))
            y = pm.Data("y", np.zeros(n), dims="obs_id")

            alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.Exponential("sigma_gamma", lam=0.1)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')

            loglambda = alpha + gamma[with_setting_loc_id] + X @ beta
            lambda_ = pm.Deterministic("lambda", pm.math.exp(loglambda))
            survey_rides = pm.Poisson(self.target_variable, mu=lambda_, observed=y, dims="obs_id")
        return known_grouped_partialpooled_model

    def pred_logpmf(self, y, post_pred):
        return poisson.logpmf(y, post_pred['lambda'])

