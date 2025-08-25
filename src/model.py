# model.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

@dataclass
class ESSParams:
    e_cap_mwh: float = 100.0
    p_ch_max_mw: float = 50.0
    p_dis_max_mw: float = 50.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    soc_init: float = 0.5
    soc_final_min: float = 0.5

@dataclass
class Costs:
    grid_mwh: np.ndarray            # shape (T,)
    c_ch: float = 2.0               # charge handling ($/MWh)
    c_dis: float = 2.0              # discharge handling ($/MWh)
    c_lns: float = 5000.0
    c_curtail: float = 5.0
    c_deg: float = 0.0              # NEW: degradation ($/MWh throughput)
    lambda_ramp: float = 0.0        # NEW: ramp penalty weight
    ramp_limit: float | None = None # NEW: |ΔP_grid| <= ramp_limit if not None

def _build_det_lp(demand, res, params: ESSParams, costs: Costs):
    """
    Variables (block order) length T each unless stated:
      [P_ch, P_dis, P_grid, SOC, LNS, CURT, z]   where z[t] ≈ |P_grid[t]-P_grid[t-1]| for t>=1, and z[0]=0
    Objective: grid + (c_ch+c_deg)P_ch + (c_dis+c_deg)P_dis + c_lns*LNS + c_curt*CURT + lambda_ramp * sum(z)
    """
    T = len(demand)
    K = 7                      # 6 original blocks + z
    n = K * T
    def idx(t,k): return t + k*T          # k:0ch,1dis,2grid,3soc,4lns,5curt,6z

    c = np.zeros(n)
    for t in range(T):
        c[idx(t,0)] = costs.c_ch + costs.c_deg
        c[idx(t,1)] = costs.c_dis + costs.c_deg
        c[idx(t,2)] = costs.grid_mwh[t]
        c[idx(t,4)] = costs.c_lns
        c[idx(t,5)] = costs.c_curtail
        c[idx(t,6)] = costs.lambda_ramp

    A_ub=[]; b_ub=[]

    # Power and SOC bounds (as inequalities)
    for t in range(T):
        r=np.zeros(n); r[idx(t,0)]=1; A_ub.append(r); b_ub.append(params.p_ch_max_mw)
        r=np.zeros(n); r[idx(t,1)]=1; A_ub.append(r); b_ub.append(params.p_dis_max_mw)
        r=np.zeros(n); r[idx(t,3)]=1; A_ub.append(r); b_ub.append(params.e_cap_mwh)
        r=np.zeros(n); r[idx(t,3)]=-1; A_ub.append(r); b_ub.append(0.0)

    # Terminal SOC >= target
    r=np.zeros(n); r[idx(T-1,3)]=-1; A_ub.append(r); b_ub.append(-params.soc_final_min*params.e_cap_mwh)

    # Ramp linearisation (t>=1):
    # z[t] >=  P_grid[t]-P_grid[t-1]
    # z[t] >= -P_grid[t]+P_grid[t-1]
    for t in range(1,T):
        r=np.zeros(n); r[idx(t,6)]=1; r[idx(t,2)] += -1; r[idx(t-1,2)] += 1  # z - (P_t - P_{t-1}) >= 0
        A_ub.append(r); b_ub.append(0.0)
        r=np.zeros(n); r[idx(t,6)]=1; r[idx(t,2)] += 1;  r[idx(t-1,2)] += -1 # z - (-(P_t - P_{t-1})) >= 0
        A_ub.append(r); b_ub.append(0.0)

    # Optional ramp limit
    if costs.ramp_limit is not None:
        R = float(costs.ramp_limit)
        for t in range(1,T):
            r=np.zeros(n); r[idx(t,2)] += 1;  r[idx(t-1,2)] += -1  # (P_t - P_{t-1}) <= R
            A_ub.append(r); b_ub.append(R)
            r=np.zeros(n); r[idx(t,2)] += -1; r[idx(t-1,2)] += 1   # -(P_t - P_{t-1}) <= R
            A_ub.append(r); b_ub.append(R)

    A_eq=[]; b_eq=[]

    # Power balance (for each t): P_grid + P_dis + LNS - P_ch - CURT = demand - res
    for t in range(T):
        r=np.zeros(n)
        r[idx(t,2)]=1; r[idx(t,1)]=1; r[idx(t,4)]=1; r[idx(t,0)]=-1; r[idx(t,5)]=-1
        A_eq.append(r); b_eq.append(demand[t]-res[t])

    # SOC dynamics
    for t in range(T-1):
        r=np.zeros(n)
        r[idx(t+1,3)]=1; r[idx(t,3)]=-1
        r[idx(t,0)]=-params.eta_ch; r[idx(t,1)]=+1.0/params.eta_dis
        A_eq.append(r); b_eq.append(0.0)

    # Initial SOC
    r=np.zeros(n); r[idx(0,3)]=1; A_eq.append(r); b_eq.append(params.soc_init*params.e_cap_mwh)

    bounds=[]
    bounds += [(0, params.p_ch_max_mw)]*T
    bounds += [(0, params.p_dis_max_mw)]*T
    bounds += [(0, None)]*T                  # grid import >=0
    bounds += [(0, params.e_cap_mwh)]*T
    bounds += [(0, None)]*T                  # LNS
    bounds += [(0, None)]*T                  # Curtail
    bounds += [(0, None)]*T                  # z

    return c, np.vstack(A_ub), np.array(b_ub), np.vstack(A_eq), np.array(b_eq), bounds, T

def optimize_deterministic(demand, res, params: ESSParams, costs: Costs):
    c,A_ub,b_ub,A_eq,b_eq,bounds,T = _build_det_lp(demand, res, params, costs)
    sol = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    if not sol.success:
        raise RuntimeError("Deterministic LP failed: " + sol.message)
    x=sol.x; sl=lambda k: slice(k*T,(k+1)*T)
    return {'P_ch':x[sl(0)], 'P_dis':x[sl(1)], 'P_grid':x[sl(2)], 'SOC':x[sl(3)], 'LNS':x[sl(4)], 'Curtail':x[sl(5)], 'z':x[sl(6)], 'obj':sol.fun}

def optimize_stochastic_robust(D, R, pi, params: ESSParams, costs: Costs):
    """
    Non‑anticipative core vars across scenarios: P_ch,P_dis,P_grid,SOC and z.
    Scenario‑specific: LNS_s, CURT_s.
    """
    S,T = D.shape
    # Core blocks: P_ch,P_dis,P_grid,SOC,z  → 5T
    # Per-scenario blocks: LNS_s, CURT_s    → 2T each
    n_core = 5*T
    n_scn  = 2*T
    n = n_core + S*n_scn

    def ic(t,k): return t + k*T               # 0ch,1dis,2grid,3soc,4z
    def isv(s,t,k): return n_core + s*n_scn + t + k*T  # 0 LNS_s, 1 CURT_s

    c = np.zeros(n)
    for t in range(T):
        c[ic(t,0)] = costs.c_ch + costs.c_deg
        c[ic(t,1)] = costs.c_dis + costs.c_deg
        c[ic(t,2)] = costs.grid_mwh[t]
        c[ic(t,4)] = costs.lambda_ramp
    for s in range(S):
        for t in range(T):
            c[isv(s,t,0)] = pi[s]*costs.c_lns
            c[isv(s,t,1)] = pi[s]*costs.c_curtail

    A_ub=[]; b_ub=[]

    # Core power/SOC bounds
    for t in range(T):
        r=np.zeros(n); r[ic(t,0)]=1; A_ub.append(r); b_ub.append(params.p_ch_max_mw)
        r=np.zeros(n); r[ic(t,1)]=1; A_ub.append(r); b_ub.append(params.p_dis_max_mw)
        r=np.zeros(n); r[ic(t,3)]=1; A_ub.append(r); b_ub.append(params.e_cap_mwh)
        r=np.zeros(n); r[ic(t,3)]=-1; A_ub.append(r); b_ub.append(0.0)
    r=np.zeros(n); r[ic(T-1,3)]=-1; A_ub.append(r); b_ub.append(-params.soc_final_min*params.e_cap_mwh)

    # Ramp linearisation on common P_grid
    for t in range(1,T):
        r=np.zeros(n); r[ic(t,4)]=1; r[ic(t,2)] += -1; r[ic(t-1,2)] += 1
        A_ub.append(r); b_ub.append(0.0)
        r=np.zeros(n); r[ic(t,4)]=1; r[ic(t,2)] += 1;  r[ic(t-1,2)] += -1
        A_ub.append(r); b_ub.append(0.0)

    # Optional ramp limit
    if costs.ramp_limit is not None:
        Rlim = float(costs.ramp_limit)
        for t in range(1,T):
            r=np.zeros(n); r[ic(t,2)] += 1;  r[ic(t-1,2)] += -1
            A_ub.append(r); b_ub.append(Rlim)
            r=np.zeros(n); r[ic(t,2)] += -1; r[ic(t-1,2)] += 1
            A_ub.append(r); b_ub.append(Rlim)

    A_eq=[]; b_eq=[]

    # Scenario power balance using shared (non‑anticipative) P_ch,P_dis,P_grid and scenario LNS/CURT
    for s in range(S):
        for t in range(T):
            r=np.zeros(n)
            r[ic(t,2)]=1; r[ic(t,1)]=1; r[isv(s,t,0)]=1; r[ic(t,0)]=-1; r[isv(s,t,1)]=-1
            A_eq.append(r); b_eq.append(D[s,t]-R[s,t])

    # SOC dynamics on shared SOC
    for t in range(T-1):
        r=np.zeros(n)
        r[ic(t+1,3)]=1; r[ic(t,3)]=-1; r[ic(t,0)]=-params.eta_ch; r[ic(t,1)]=+1.0/params.eta_dis
        A_eq.append(r); b_eq.append(0.0)
    r=np.zeros(n); r[ic(0,3)]=1; A_eq.append(r); b_eq.append(params.soc_init*params.e_cap_mwh)

    bounds=[]
    bounds += [(0, params.p_ch_max_mw)]*T
    bounds += [(0, params.p_dis_max_mw)]*T
    bounds += [(0, None)]*T          # grid
    bounds += [(0, params.e_cap_mwh)]*T
    bounds += [(0, None)]*T          # z
    for s in range(S):
        bounds += [(0, None)]*T      # LNS_s
        bounds += [(0, None)]*T      # CURT_s

    sol = linprog(c, A_ub=np.vstack(A_ub), b_ub=np.array(b_ub), A_eq=np.vstack(A_eq), b_eq=np.array(b_eq), bounds=bounds, method='highs')
    if not sol.success:
        raise RuntimeError("Stochastic LP failed: " + sol.message)
    x=sol.x
    return {'P_ch':x[0*T:1*T], 'P_dis':x[1*T:2*T], 'P_grid':x[2*T:3*T], 'SOC':x[3*T:4*T], 'z':x[4*T:5*T], 'obj':sol.fun}
