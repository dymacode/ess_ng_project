
from __future__ import annotations
import numpy as np

def ess_efficiency(P_ch, P_dis):
    e_in = float(np.sum(P_ch)); e_out = float(np.sum(P_dis))
    return 0.0 if e_in <= 1e-12 else 100.0 * e_out / e_in

def padr(series):
    s = np.asarray(series, dtype=float)
    m = float(np.mean(s))
    return float('nan') if m <= 1e-12 else float(np.max(s)/m)

def res_utilisation(P_ch, res):
    used = float(np.sum(np.minimum(P_ch, res))); tot=float(np.sum(res))
    return 0.0 if tot <= 1e-12 else 100.0 * used / tot

def reliability(LNS, demand):
    dsum=float(np.sum(demand)); return 100.0 if dsum<=1e-12 else 100.0*(dsum-float(np.sum(LNS)))/dsum

def ramp_stats(P_grid):
    d = np.diff(np.asarray(P_grid, dtype=float))
    return float(np.std(d)), float(np.quantile(np.abs(d), 0.95))

def total_cost(cost_grid, P_grid, c_ch, P_ch, c_dis, P_dis, c_lns, LNS, c_curt, CURT):
    return float(np.sum(cost_grid*P_grid + c_ch*P_ch + c_dis*P_dis + c_lns*LNS + c_curt*CURT))
