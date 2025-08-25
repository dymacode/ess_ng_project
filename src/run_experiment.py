# run_experiment.py
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Make local modules importable
THIS = Path(__file__).resolve()
SRC_DIR = THIS.parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import load_and_build_profiles
from scenario import make_scenarios
from model import ESSParams, Costs, optimize_deterministic, optimize_stochastic_robust
from kpis import ess_efficiency, padr, res_utilisation, reliability, ramp_stats, total_cost

# --- Tariffs ---
def tariff_base(hours: np.ndarray) -> np.ndarray:
    # Peak 17-22
    return np.where((hours >= 17) & (hours <= 22), 120.0, 40.0).astype(float)

def tariff_steep(hours: np.ndarray) -> np.ndarray:
    # Stronger evening peak and mild morning peak
    return np.where((hours >= 17) & (hours <= 22), 200.0,
           np.where((hours >= 6) & (hours <= 9), 80.0, 35.0)).astype(float)

def eval_policy(name, P_ch, P_dis, P_grid, demand, res, cost_grid, costs):
    CURT = np.maximum(0.0, res - (demand - P_grid - P_dis + P_ch))  # curtailed RES
    LNS  = np.maximum(0.0, (demand - res + P_ch - P_dis) - P_grid)  # load not served
    out = dict(
        name=name,
        eff_pct=ess_efficiency(P_ch, P_dis),
        padr=padr(P_grid),
        cost_total=total_cost(cost_grid, P_grid, costs.c_ch, P_ch, costs.c_dis, P_dis, costs.c_lns, LNS, costs.c_curtail, CURT),
        res_util_pct=res_utilisation(P_ch, res),
        reliability_pct=reliability(LNS, demand),
    )
    rs, rp95 = ramp_stats(P_grid)
    out['ramp_std'] = rs
    out['ramp_p95'] = rp95
    return out

def main():
    ap = argparse.ArgumentParser(description="ESS optimisation with CLI for ramp/degradation/sigma/horizon.")
    ap.add_argument("--lambda-ramp", type=float, default=0.0, help="Ramp penalty weight λ (>=0).")
    ap.add_argument("--ramp-limit", type=float, default=None, help="Rmax (MW/h) for |ΔP_grid|. Omit for no hard limit.")
    ap.add_argument("--c-deg", type=float, default=0.0, help="Degradation cost ($/MWh) added to charge + discharge.")
    ap.add_argument("--sigma-dem", type=float, default=0.06, help="Demand scenario spread (std of multiplicative noise).")
    ap.add_argument("--sigma-res", type=float, default=0.12, help="RES scenario spread (std of multiplicative noise).")
    ap.add_argument("--horizon-days", type=int, default=7, help="Horizon length in days.")
    ap.add_argument("--start", type=str, default="2023-03-01 00:00:00", help="Start timestamp (YYYY-MM-DD HH:MM:SS).")
    ap.add_argument("--tariff", choices=["base","steep"], default="base", help="Tariff shape.")
    args = ap.parse_args()

    DATA_DIR = ROOT / "data"
    RESULTS_DIR = ROOT / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load & slice horizon
    end_ts = (pd.to_datetime(args.start) + pd.Timedelta(days=args.horizon_days) - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    df = load_and_build_profiles(DATA_DIR, pv_capacity_mw=120.0, wind_capacity_mw=80.0, pv_eff=0.85,
                                 start=args.start, end=end_ts)

    hours = df['timestamp'].dt.hour.values
    if args.tariff == "base":
        cost_grid = tariff_base(hours)
    else:
        cost_grid = tariff_steep(hours)

    demand = df['demand_mw'].to_numpy()
    res    = df['res_mw'].to_numpy()

    params = ESSParams(
        e_cap_mwh=100.0, p_ch_max_mw=50.0, p_dis_max_mw=50.0,
        eta_ch=0.95, eta_dis=0.95, soc_init=0.5, soc_final_min=0.5
    )
    costs = Costs(
        grid_mwh=cost_grid, c_ch=2.0, c_dis=2.0, c_lns=5000.0, c_curtail=5.0,
        c_deg=args.c_deg, lambda_ramp=args.lambda_ramp,
        ramp_limit=(None if args.ramp_limit is None else float(args.ramp_limit))
    )

    # Deterministic
    det = optimize_deterministic(demand, res, params, costs)

    # Stochastic (train scenarios)
    Dtr, Rtr, pi = make_scenarios(df, S=30, seed=123, sigma_dem=args.sigma_dem, sigma_res=args.sigma_res, rho=0.6)
    sto = optimize_stochastic_robust(Dtr, Rtr, pi, params, costs)

    # In-sample KPIs
    summary = []
    summary.append(eval_policy("deterministic", det['P_ch'], det['P_dis'], det['P_grid'], demand, res, cost_grid, costs))
    summary.append(eval_policy("stochastic_robust", sto['P_ch'], sto['P_dis'], sto['P_grid'], demand, res, cost_grid, costs))

    # Out-of-sample KPIs (means across test scenarios)
    Dte, Rte, _ = make_scenarios(df, S=40, seed=321, sigma_dem=args.sigma_dem, sigma_res=args.sigma_res, rho=0.6)
    rows_det, rows_sto = [], []
    for s in range(Dte.shape[0]):
        rows_det.append(eval_policy(f"det_s{s}", det['P_ch'], det['P_dis'], det['P_grid'], Dte[s], Rte[s], cost_grid, costs))
        rows_sto.append(eval_policy(f"sto_s{s}", sto['P_ch'], sto['P_dis'], sto['P_grid'], Dte[s], Rte[s], cost_grid, costs))

    det_oos = pd.DataFrame(rows_det)
    sto_oos = pd.DataFrame(rows_sto)
    det_mean = det_oos.mean(numeric_only=True).to_dict(); det_mean['name']="det_mean"
    sto_mean = sto_oos.mean(numeric_only=True).to_dict(); sto_mean['name']="sto_mean"
    summary.extend([det_mean, sto_mean])

    df_summary = pd.DataFrame(summary)

    # Per-run result folder (encodes args)
    run_tag = f"cli_run_lambda{args.lambda_ramp}_R{args.ramp_limit}_deg{args.c_deg}_sig{args.sigma_dem}-{args.sigma_res}_H{args.horizon_days}_{args.tariff}"
    OUT = RESULTS_DIR / run_tag
    OUT.mkdir(parents=True, exist_ok=True)

    df_summary.to_csv(OUT / "summary_kpis.csv", index=False)
    det_oos.to_csv(OUT / "det_out_of_sample.csv", index=False)
    sto_oos.to_csv(OUT / "sto_out_of_sample.csv", index=False)

    # --- Figures ---
    labels = ["ESS Efficiency (%)","PADR","Reliability (%)","RES Utilisation (%)","Total Cost (×1e3)"]
    det_vals = [
        df_summary.loc[df_summary['name']=="deterministic", 'eff_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="deterministic", 'padr'].iloc[0],
        df_summary.loc[df_summary['name']=="deterministic", 'reliability_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="deterministic", 'res_util_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="deterministic", 'cost_total'].iloc[0] / 1000.0
    ]
    sto_vals = [
        df_summary.loc[df_summary['name']=="stochastic_robust", 'eff_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="stochastic_robust", 'padr'].iloc[0],
        df_summary.loc[df_summary['name']=="stochastic_robust", 'reliability_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="stochastic_robust", 'res_util_pct'].iloc[0],
        df_summary.loc[df_summary['name']=="stochastic_robust", 'cost_total'].iloc[0] / 1000.0
    ]

    X = np.arange(len(labels)); bar_w = 0.35
    plt.figure(figsize=(10,5))
    plt.bar(X - bar_w/2, det_vals, bar_w, label='Deterministic')
    plt.bar(X + bar_w/2, sto_vals, bar_w, label='Stochastic-Robust')
    plt.xticks(X, labels, rotation=15)
    plt.title("In-sample KPI Comparison (Cost scaled ×1e3)")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "kpi_comparison.png", dpi=160)

    # In-sample vs out-of-sample (no cost)
    metrics = ['eff_pct','padr','reliability_pct','res_util_pct']
    name_map = {'deterministic':'Det (in)','stochastic_robust':'Sto (in)','det_mean':'Det (oos)','sto_mean':'Sto (oos)'}
    df_plot = df_summary[df_summary['name'].isin(name_map.keys())].copy()
    plt.figure(figsize=(12,6))
    bw=0.2; X2=np.arange(len(metrics))
    for i,key in enumerate(df_plot['name']):
        vals = [df_plot.loc[df_plot['name']==key, m].values[0] for m in metrics]
        plt.bar(X2 + (i-1.5)*bw, vals, bw, label=name_map[key])
    plt.xticks(X2, ["Efficiency","PADR","Reliability","RES Util"], rotation=0)
    plt.title("KPIs (In-sample vs Out-of-sample means) — no cost")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "kpis_in_vs_oos.png", dpi=160)

    # Cost only
    plt.figure(figsize=(8,5))
    cost_vals = [df_plot.loc[df_plot['name']==key, 'cost_total'].values[0] for key in df_plot['name']]
    plt.bar(range(len(cost_vals)), cost_vals, tick_label=[name_map[k] for k in df_plot['name']])
    plt.xticks(rotation=0); plt.ylabel("Total Cost"); plt.title("Total Cost — In vs OOS mean")
    plt.tight_layout(); plt.savefig(OUT / "kpis_cost_in_vs_oos.png", dpi=160)

    # 48h time-series preview
    win = slice(0, min(48, len(df)))
    plt.figure(figsize=(10,4))
    plt.plot(df['timestamp'].values[win], df['demand_mw'].values[win], label='Demand (MW)')
    plt.plot(df['timestamp'].values[win], df['res_mw'].values[win], label='RES (MW)')
    plt.plot(df['timestamp'].values[win], det['P_grid'][win], label='Grid_det (MW)')
    plt.plot(df['timestamp'].values[win], sto['P_grid'][win], label='Grid_sto (MW)')
    plt.xlabel('Time'); plt.ylabel('MW'); plt.title('48h: Demand/RES vs Grid Imports')
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / "comparison_48h.png", dpi=160)

    print(f"Saved results to: {OUT}")
    return df_summary

if __name__ == "__main__":
    main()
