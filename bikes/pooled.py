import pandas as pd
import patsy
import numpy as np
import pymc as pm
from scipy.special import logsumexp
from scipy.stats import norm, poisson
import arviz as az
import heapq
import xarray as xr


class PooledModel:
    """Pooled regression model.
    """
    def __init__(self, formula, data, nfolds=5, progressbar=False, target_variable='survey_rides'):
        self.formula = formula
        self.cases = data.copy()
        self.cases.id = self.cases.id.astype(int)
        self.progressbar = progressbar
        self.target_variable = target_variable
        # impute missing values etc for prediction set
        self.cases[self.target_variable] = self.cases[self.target_variable].fillna(self.cases[self.target_variable].mean())
        self.cases['log_inc'] = self.cases['log_inc'].fillna(self.cases['log_inc'].mean())
        self.cases['Cycle_per_k'] = self.cases['Cycle_per_k'].fillna(self.cases['Cycle_per_k'].mean())
        self.cases['distance_to_cbd_km'] = self.cases['distance_to_cbd_km'].fillna(self.cases['distance_to_cbd_km'].mean())
        self.cases[self.target_variable] = pd.to_numeric(self.cases[self.target_variable]).fillna(-999)

        # design matrix for all cases, subsetted depending on context/model
        # stored as pandas dataframe to make subsetting and manipulation easy
        self._y, self._X = patsy.dmatrices(
            self.formula, self.cases, return_type='dataframe', NA_action='raise')

        self.all_settings = self.cases.setting.unique()
        self.train_settings = self.cases.loc[self.cases.is_train, 'setting'].unique()
        # settings where effect is to be imputed from group prior
        self.unknown_settings = list(set(self.all_settings) - set(self.train_settings))

        self.within_sample_model = self._make_within_sample_model(self.cases.is_train)
        self.out_of_sample_model = self._make_out_of_sample_model(~self.cases.is_train)

        # annotate cross-validation folds
        folds = [(0,[]) for _ in range(nfolds)]
        for setting, n in self.cases['setting'].value_counts().items():
            fold_n, fold_settings = heapq.heappop(folds)
            fold_settings.append(setting)
            fold_n += n
            heapq.heappush(folds, (fold_n, fold_settings))
        fold_map = {}
        for i, (fold_n, fold_settings) in enumerate(folds):
            for fold_setting in fold_settings:
                fold_map[fold_setting] = i
        self.cases['groupwise_fold'] = self.cases['setting'].map(fold_map)
        self.cases['itemwise_fold'] = pd.to_numeric(self.cases['id']).apply(lambda x: x%nfolds)

    def _make_within_sample_model(self, subset):
        """Construct within-sample model. Takes data as parameter to enable CV."""
        raise NotImplementedError("Not implemented")

    def fit_within_sample_model(self, use_vi=True, compute_log_likelihood=False, random_seed=123):
        with self.within_sample_model:
            if use_vi:
                approx = pm.fit(n=100_000, method='advi', random_seed=random_seed, progressbar=self.progressbar)
                trace = approx.sample(draws=2000, random_seed=random_seed)
            else:
                trace = pm.sample(draws=2000, tune=1000, random_seed=random_seed)
            if compute_log_likelihood:
                self.compute_log_likelihood(trace)
            return trace

    def stratified_kfold_cv(self, trace, niter=50_000, random_seed=123):
        # out of sample log density for pooled model, use VI to fit
        elpd_contribs = []
        for k in self.cases['groupwise_fold'].unique():
            fold_train = self.cases.is_train & (self.cases.groupwise_fold != k)
            fold_test = self.cases.is_train & (self.cases.groupwise_fold == k)
            with self._make_within_sample_model(fold_train):
                approx = pm.fit(
                    n=niter,
                    method='advi',
                    progressbar=self.progressbar,
                    # start=start,
                    # start_sigma=start_sigma
                    )
                trace = approx.sample(draws=2000, random_seed=random_seed)
            with self._make_out_of_sample_model(fold_test):
                pred_draws = pm.sample_posterior_predictive(
                    trace,
                    var_names=self.predict_variables,
                    random_seed=random_seed,
                    progressbar=self.progressbar
                )
            # manually construct linear predictor because it's too much of a pain to construct
            # a separate model for posterior predictive sampling
            _y_k = self._y.loc[fold_test, 'survey_rides'].to_numpy().squeeze()
            stacked_post = pred_draws.posterior_predictive.stack(draws=['chain','draw'])
            log_py_hat_draws = self.pred_logpmf(_y_k.reshape(-1,1), stacked_post)
            log_py_hat = logsumexp(log_py_hat_draws, axis=1) - np.log(log_py_hat_draws.shape[1])
            elpd_contrib = log_py_hat.sum()
            if np.isnan(elpd_contrib):
                raise ValueError(f"elpd_contrib is nan for fold {k}")
            elpd_contribs.append(float(elpd_contrib))
        elpd = float(np.sum(elpd_contribs))
        return elpd, elpd_contribs

    def compute_log_likelihood(self, trace, random_seed=123):
        """Add log likelihood to trace"""
        with self.within_sample_model:
            # trace.log_likelihood = self.within_sample_model.compile_logp()(trace)
            pred = pm.sample_posterior_predictive(
                trace,
                var_names=self.predict_variables,
                random_seed=random_seed,
                progressbar=self.progressbar
            )
            _y = self._y[self.cases.is_train]
            # dimensions for broadcasting: (n_obs, draws)
            stacked_post = pred.posterior_predictive.stack(draws=['chain','draw'])
            log_py_hat_draws = self.pred_logpmf(_y.to_numpy().reshape((-1,1)), stacked_post)
            log_py_hat_draws = np.swapaxes(log_py_hat_draws, 0, 1).reshape((1,)+log_py_hat_draws.shape)
            trace.log_likelihood = xr.Dataset({'log_likelihood': (('chain','draw','obs_id'), log_py_hat_draws)})
        return trace

    def pred_logpmf(self, y, **kwargs):
        raise NotImplementedError("Not implemented")

    def psis_loo_cv(self, trace, random_seed=123):
        """Compute LOO for within-sample model. Note this seems to fail, so we don't use it."""
        if not hasattr(trace, 'log_likelihood'):
            self.compute_log_likelihood(trace)
        return az.loo(trace, self.within_sample_model)

    def waic(self, trace, random_seed=123):
        """Compute WAIC for within-sample model."""
        if not hasattr(trace, 'log_likelihood'):
            self.compute_log_likelihood(trace, random_seed=random_seed)
        return az.waic(trace)

    def _make_out_of_sample_model(self, subset):
        """Create the unknown settings model for the given data subset."""
        raise NotImplementedError("Not implemented")

    def predict(self, trace, random_seed=123):
        with self.out_of_sample_model:
            oos_draws = pm.sample_posterior_predictive(
                trace,
                var_names=["survey_rides"],
                random_seed=random_seed,
                progressbar=self.progressbar
            )
        # fake a dataset that "predicts" the training data
        sr = self.cases.loc[self.cases.is_train, 'survey_rides'].to_numpy().squeeze()
        tile_shape = oos_draws.posterior_predictive['survey_rides'].shape[:-1]+(1,)
        data_as_draws = np.tile(sr[np.newaxis, np.newaxis, :], tile_shape)
        ids = self.cases.loc[self.cases.is_train, 'id'].to_numpy().squeeze()
        fake_draws_dataset = xr.Dataset(dict(
            survey_rides=(('chain','draw','obs_id'), data_as_draws),
            ),
            coords=dict(
                chain=('chain', [0]),
                draw=('draw', np.arange(2_000)),
                obs_id=('obs_id', ids),
            )
        )
        combined = xr.concat([
            oos_draws.posterior_predictive,
            fake_draws_dataset
        ], dim='obs_id').sortby('obs_id')
        return combined

    def predict_summary(self, trace, random_seed=123):
        pred = self.predict(trace, random_seed=random_seed)
        # summarize by observation
        m = pred.survey_rides.mean(dim=['chain','draw']).to_pandas()
        qs = pred.survey_rides.quantile(dim=['chain','draw'], q=[0.05, 0.25, 0.75, 0.95]).to_pandas().T
        m.columns = ['mean']
        qs.columns = ['q5', 'q25', 'q75', 'q95']
        obs_summary = pd.concat([m, qs], axis=1)
        # summarize by setting: can we do this with xarray?
        setting_map = self.cases[['id', 'setting']].to_dict(orient='index')
        setting_dim = [setting_map.get(int(i), dict(setting=None))['setting'] for i in pred.coords['obs_id'].values]
        pred_setting = (
            pred
            .assign_coords(setting=('obs_id', setting_dim))
            .groupby('setting')
            .sum(dim='obs_id')
        )
        setting_means = pred_setting.survey_rides.mean(dim=['chain','draw']).to_pandas()
        setting_means.columns = ['mean']
        setting_quantiles = pred_setting.survey_rides.quantile(dim=['chain','draw'], q=[0.05, 0.25, 0.75, 0.95]).to_pandas().T
        setting_quantiles.columns = ['q5', 'q25', 'q75', 'q95']
        setting_summary = pd.concat([setting_means, setting_quantiles], axis=1)
        # summarize by session
        setting_map = self.cases[['id', 'setting', 'session']].to_dict(orient='index')
        session_dim = [setting_map.get(int(i), dict(session=None))['session'] for i in pred.coords['obs_id'].values]
        pred_session = (
            pred
            .assign_coords(session=('obs_id', session_dim))
            .groupby('session')
            .sum(dim='obs_id')
        )
        session_means = pred_session.survey_rides.mean(dim=['chain','draw']).to_pandas()
        session_means.columns = ['mean']
        session_quantiles = pred_session.survey_rides.quantile(dim=['chain','draw'], q=[0.05, 0.25, 0.75, 0.95]).to_pandas().T
        session_quantiles.columns = ['q5', 'q25', 'q75', 'q95']
        session_summary = pd.concat([session_means, session_quantiles], axis=1)
        return {'obs': obs_summary, 'setting': setting_summary, 'session': session_summary}


class PooledPoissonModel(PooledModel):
    """Model for Poisson regression with grouped partial pooling.
    """
    predict_variables = ["lambda"]
    
    def __init__(self, formula, data, nfolds=5, progressbar=False, target_variable='survey_rides'):
        super().__init__(formula, data, nfolds=5, progressbar=False, target_variable=target_variable)
        # right-shift so that target variable is positive
        shift_by = - np.maximum(0, self.cases[self.target_variable].min())
        if shift_by > 0:
            print(f"Warning: right-shifting target variable by {shift_by}")
        self.cases[self.target_variable] = self.cases[self.target_variable] + shift_by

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

            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            lambda_ = pm.Deterministic("lambda", pm.math.exp(X @ beta))
            survey_rides = pm.Poisson("survey_rides", mu=lambda_, observed=y, dims="obs_id")

        return grouped_partialpooled_model

    def _make_out_of_sample_model(self, subset):
        """Fit the unknown settings model for the given data subset."""
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        coords = dict(
            obs_id = cases['id'].tolist(),
            covariate = _X.columns.tolist(),
        )
        with pm.Model(coords=coords) as model:
            n, k = _X.shape
            X = pm.Data("X", _X, dims=("obs_id", "covariate"))
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            lambda_ = pm.Deterministic("lambda", pm.math.exp(X @ beta))
            survey_rides = pm.Poisson("survey_rides", mu=lambda_, dims="obs_id")
        return model

    def pred_logpmf(self, y, post_pred):
        return poisson.logpmf(y, post_pred['lambda'])


class PooledGaussianModel(PooledModel):
    """Model for Gaussian regression with grouped partial pooling.
    """
    predict_variables = ["mu", "sigma"]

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

            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            mu = pm.Deterministic("mu", X @ beta)
            survey_rides = pm.Normal("survey_rides", mu=mu, sigma=sigma, observed=y, dims="obs_id")

        return grouped_partialpooled_model

    def _make_out_of_sample_model(self, subset):
        """Fit the unknown settings model for the given data subset."""
        cases = self.cases.loc[subset]
        _X = self._X.loc[subset,:]
        coords = dict(
            obs_id = cases['id'].tolist(),
            covariate = _X.columns.tolist(),
        )
        with pm.Model(coords=coords) as model:
            n, k = _X.shape
            X = pm.Data("X", _X, dims=("obs_id", "covariate"))
            beta = pm.Normal("beta", mu=0, sigma=1., shape=k, dims='covariate')
            sigma = pm.HalfNormal("sigma", sigma=1.)
            mu = pm.Deterministic("mu", X @ beta)
            survey_rides = pm.Normal("survey_rides", mu=mu, sigma=sigma, dims="obs_id")
        return model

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
