
from __future__ import annotations
import numpy as np, math

def make_scenarios(df, S=40, seed=123, sigma_dem=0.06, sigma_res=0.12, rho=0.6):
    rng = np.random.default_rng(seed)
    base_d = df['demand_mw'].to_numpy()
    base_r = df['res_mw'].to_numpy()
    T = len(base_d)
    D = np.zeros((S,T)); R = np.zeros((S,T))
    for s in range(S):
        eD = rng.normal(0, sigma_dem, T)
        eG = rng.normal(0, sigma_res, T)
        for t in range(1,T):
            eD[t] = rho*eD[t-1] + math.sqrt(1-rho**2)*eD[t]
            eG[t] = rho*eG[t-1] + math.sqrt(1-rho**2)*eG[t]
        D[s] = np.maximum(base_d*(1+eD), 10.0)
        R[s] = np.maximum(base_r*(1+eG), 0.0)
    pi = np.ones(S)/S
    return D, R, pi
