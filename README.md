# ESS Stochastic Optimization (Nigeria 2023)

Modular research code that:

- Loads Nigeria 2023 hourly demand + Renewables.ninja irradiance & wind speed
- Builds PV/Wind RES series and a test horizon
- Solves deterministic vs scenario-based stochastic‑robust ESS schedules (LP)
- Computes KPIs (Efficiency, PADR, Cost, RES Utilisation, Reliability)
- Saves results CSVs and download‑ready KPI images



# Base settings, 7 days, modest uncertainty, no ramp penalty/limit, no degradation

python src/run_experiment.py --horizon-days 7 --sigma-dem 0.06 --sigma-res 0.12 --lambda-ramp 0 --c-deg 0

# Add ramp penalty and ramp limit + small degradation

python src/run_experiment.py --lambda-ramp 10 --ramp-limit 150 --c-deg 1.0 --sigma-dem 0.06 --sigma-res 0.12 --horizon-days 7

# Steeper tariff & wider uncertainty for robustness testing

python src/run_experiment.py --tariff steep --lambda-ramp 20 --ramp-limit 100 --c-deg 2.0 --sigma-dem 0.10 --sigma-res 0.18 --horizon-days 14


source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_experiment.py