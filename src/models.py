# -*- coding: utf-8 -*-
"""
模型定义（独立模块）。

单独成文件的原因：训练脚本与 Web 应用都要加载模型。
pickle 会记录类所在的模块路径，若类定义在 train.py 且以 __main__ 运行，
存出来的是 __main__.TauModel，换到 app.py 加载就会报
"Can't get attribute 'TauModel' on <module '__main__'>"。
放进 models.py 后，两边都 import 同一个模块路径。
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

RNG = 42

BASE_FEATS = ["b", "h0", "lam", "rho", "fcu"]
TAU_FEATS = ["lam", "rho", "fcu", "ft", "fc", "rho_frac", "inv_lam1", "ft_cbrt"]


def add_phys(d):
    """补齐物理派生特征。"""
    d = d.copy()
    d["ft"] = 0.395 * d["fcu"] ** 0.55
    d["fc"] = 0.76 * d["fcu"]
    d["rho_frac"] = d["rho"] / 100.0
    d["inv_lam1"] = 1.0 / (d["lam"] + 1.0)
    d["ft_cbrt"] = d["ft"] ** (1.0 / 3.0)
    d["bh0_ft"] = d["ft"] * d["b"] * d["h0"] / 1000.0
    return d


def tau_measured(d):
    """实测名义剪应力 tau = V/(b*h0)，单位 MPa。"""
    return d["V"] * 1000.0 / (d["b"] * d["h0"])


def tau_gb(d):
    """GB 50010 的名义剪应力形式：tau = 1.75/(lambda+1) * ft"""
    lam = d["lam"].clip(lower=1.5, upper=3.0)
    return 1.75 / (lam + 1.0) * d["ft"]


class TauModel:
    """tau 空间模型：内部学 log(tau)，对外给 V（kN）。"""

    def __init__(self, est, log_target=True):
        self.est = est
        self.log_target = log_target
        self.feat_names = list(TAU_FEATS)

    def fit(self, d):
        d = add_phys(d.reset_index(drop=True))
        y = tau_measured(d)
        self.est.fit(d[TAU_FEATS], np.log(y) if self.log_target else y)
        return self

    def predict_tau(self, d):
        d = add_phys(d.reset_index(drop=True))
        p = self.est.predict(d[self.feat_names])
        return np.exp(p) if self.log_target else p

    def predict(self, d):
        d = add_phys(d.reset_index(drop=True))
        return self.predict_tau(d) * d["b"] * d["h0"] / 1000.0


class ResidualTauModel:
    """物理残差混合：以 GB 50010 的 tau 为基准，用树模型学 log 残差。"""

    def __init__(self, random_state=RNG):
        self.base = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_depth=4,
            min_samples_leaf=10, l2_regularization=1.0, random_state=random_state)
        self.feat_names = None

    def _feat(self, d):
        X = d[TAU_FEATS].copy()
        X["tau_gb"] = tau_gb(d).values
        return X

    def fit(self, d):
        d = add_phys(d.reset_index(drop=True))
        X = self._feat(d)
        self.feat_names = list(X.columns)
        resid = np.log(tau_measured(d)) - np.log(tau_gb(d) + 1e-9)
        self.base.fit(X, resid)
        return self

    def predict_tau(self, d):
        d = add_phys(d.reset_index(drop=True))
        X = self._feat(d)[self.feat_names]
        return np.exp(np.log(tau_gb(d) + 1e-9) + self.base.predict(X))

    def predict(self, d):
        d = add_phys(d.reset_index(drop=True))
        return self.predict_tau(d) * d["b"] * d["h0"] / 1000.0


def make_est(kind):
    if kind == "ridge":
        return Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=3.0))])
    if kind == "rf":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                     max_features=0.7, random_state=RNG, n_jobs=-1)
    if kind == "gb":
        return HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_depth=4, min_samples_leaf=10,
            l2_regularization=1.0, random_state=RNG)


MODEL_SPECS = [
    ("Ridge(tau空间)", lambda: TauModel(make_est("ridge"))),
    ("随机森林(tau空间)", lambda: TauModel(make_est("rf"))),
    ("梯度提升树(tau空间)", lambda: TauModel(make_est("gb"))),
    ("物理残差混合(采用)", lambda: ResidualTauModel()),
]
