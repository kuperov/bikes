import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy.stats import norm
import xarray as xr
from .partial import PartialPooledModel, PartialPooledImpactModel

# --- 1. Custom Random Number Generator (for the `random` parameter) ---
def discrete_normal_rng(mu, sigma, size=None):
    """
    Random Number Generator (RNG) for a Discretized, Truncated Normal distribution
    """
    continuous_draws = np.random.normal(loc=mu, scale=sigma, size=size)
    return np.round(continuous_draws).astype(np.int64)


# --- 2. Custom Log-Probability Function (for the `logp` parameter) ---
def discretized_normal_logp(value, mu, sigma):
    """
    Log-probability of the discretized Normal distribution.
    Calculated as log(CDF_upper - CDF_lower) for the bin [k-0.5, k+0.5].
    """
    z_upper = (value + 0.5 - mu) / sigma
    z_lower = (value - 0.5 - mu) / sigma
    cdf_upper = pm.math.erf(z_upper / pt.sqrt(2)) / 2 + 0.5
    cdf_lower = pm.math.erf(z_lower / pt.sqrt(2)) / 2 + 0.5
    return pt.log(cdf_upper - cdf_lower)


class PartialPooledGaussianModel(PartialPooledModel):
    """Model for Gaussian regression with grouped partial pooling.
    """
    predict_variables = ["mu", "sigma"]
    
    def __init__(self, formula, data, nfolds=5, progressbar=False):
        super().__init__(formula, data, nfolds, progressbar)
        self.cases['survey_rides'] = self.cases['survey_rides'].astype(np.int64)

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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)

            mu = pm.Deterministic("mu", gamma[loc_id] + X @ beta)
            survey_rides = pm.Normal("survey_rides", mu=mu, sigma=sigma, observed=y, dims="obs_id")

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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("unknown_gamma", mu=0, sigma=sigma_gamma, shape=len(unknown_settings), dims='sampled_setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            
            mu = pm.Deterministic("mu", gamma[unknown_setting_loc_id] + X @ beta)
            survey_rides = pm.Normal("survey_rides", mu=mu, sigma=sigma, dims="obs_id")

        return imputed_grouped_partialpooled_model

    def _make_oos_known_settings_model(self, subset):
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        loc_id, settings = cases.setting.factorize()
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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            
            mu = pm.Deterministic("mu", gamma[loc_id] + X @ beta)
            survey_rides = pm.Normal("survey_rides", mu=mu, sigma=sigma, observed=y, dims="obs_id")
        return known_grouped_partialpooled_model

    def pred_logpmf(self, y, post_pred):
        # observations are distributed as N(mu, sigma**2), but we want to score as discretized normal
        # for continuous, just return norm.logpdf((y - post_pred['mu']) / post_pred['sigma'])
        mu = post_pred['mu']
        sigma = np.clip(post_pred['sigma'], 1e-6, None)
        z_upper = (y + 0.5 - mu) / sigma
        z_lower = (y - 0.5 - mu) / sigma
        # Use log1p(exp()) trick for numerical stability when z_upper and z_lower are close
        log_cdf_upper = norm.logcdf(z_upper)
        log_cdf_lower = norm.logcdf(z_lower)
        return log_cdf_upper + np.log1p(- np.exp(log_cdf_lower - log_cdf_upper))


class PartialPooledGaussianImpactModel(PartialPooledImpactModel):
    """Model for Gaussian regression with grouped partial pooling.
    """
    predict_variables = ["mu", "sigma"]
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cases[self.target_variable] = self.cases[self.target_variable].astype(np.int64)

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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)

            mu = pm.Deterministic("mu", gamma[loc_id] + X @ beta)
            survey_rides_diff = pm.Normal(self.target_variable, mu=mu, sigma=sigma, observed=y, dims="obs_id")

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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("unknown_gamma", mu=0, sigma=sigma_gamma, shape=len(unknown_settings), dims='sampled_setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            
            mu = pm.Deterministic("mu", gamma[unknown_setting_loc_id] + X @ beta)
            survey_rides_diff = pm.Normal(self.target_variable, mu=mu, sigma=sigma, dims="obs_id")

        return imputed_grouped_partialpooled_model

    def _make_oos_known_settings_model(self, subset):
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        loc_id, settings = cases.setting.factorize()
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

            # alpha = pm.Normal("alpha", 0, sigma=1.)
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=1.)
            gamma = pm.Normal("gamma", mu=0, sigma=sigma_gamma, shape=len(settings), dims='setting')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            
            mu = pm.Deterministic("mu", gamma[loc_id] + X @ beta)
            survey_rides_diff = pm.Normal(self.target_variable, mu=mu, sigma=sigma, observed=y, dims="obs_id")
        return known_grouped_partialpooled_model

    def pred_logpmf(self, y, post_pred):
        # observations are distributed as N(mu, sigma**2), but we want to score as discretized normal
        # for continuous, just return norm.logpdf((y - post_pred['mu']) / post_pred['sigma'])
        mu = post_pred['mu']
        sigma = np.clip(post_pred['sigma'], 1e-6, None)
        z_upper = (y + 0.5 - mu) / sigma
        z_lower = (y - 0.5 - mu) / sigma
        # Use log1p(exp()) trick for numerical stability when z_upper and z_lower are close
        log_cdf_upper = norm.logcdf(z_upper)
        log_cdf_lower = norm.logcdf(z_lower)
        return log_cdf_upper + np.log1p(- np.exp(log_cdf_lower - log_cdf_upper))
