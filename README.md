# AIOps Incident Intelligence (Metrics + Traces)

End-to-end AIOps pipeline that detects production incidents using platform metrics + distributed traces and provides explainable root-cause hints.

## What it does
- Ingests KPI metrics + trace logs
- Builds 1-minute entity–KPI time series
- Detects anomalies using robust MAD z-score
- Merges anomalies into incident windows
- Hybrid detection using metrics + trace symptoms
- Streamlit dashboard to explore failures and evidence

## Results (demo day: 2020-04-11, AIOps Challenge 2020 data)

11 faults were injected into the system on this day. A fault counts as detected when an incident window on the
matching entity overlaps the fault (metrics) or when a service's trace latency/error z-score reaches 3.5 inside the
fault window, ±1 minute (traces).

| Fault type | Faults | Metrics only | Traces only | Hybrid |
|---|---|---|---|---|
| CPU fault | 4 | 3 | 0 | 3 |
| Network delay | 3 | 0 | 3 | 3 |
| Network loss | 2 | 0 | 2 | 2 |
| DB connection limit | 1 | 1 | 0 | 1 |
| DB close | 1 | 1 | 0 | 1 |
| **Total** | **11** | **5** | **5** | **10** |

- **Metrics and traces catch different failures.** Platform KPIs caught every CPU and database fault but no network
  fault; trace symptoms caught every network fault but nothing else. Together they detect 10 of 11.
- **The miss:** one CPU fault on `docker_008` showed up in neither signal.
- **Detection delay:** every metric-detected CPU fault had an incident open within 4 minutes of fault start.
- **Root-cause hints:** each incident lists its top contributing KPIs (by peak robust z-score), and each trace-detected
  fault lists the services with the largest latency spikes, e.g. `csf_004` and `csf_003` for the network-loss fault on
  `docker_007`.

### Limitations
- **Alert noise is high.** The all-KPI detector produced 388 incident windows across 54 entities on this day, far more
  than the 11 real faults, so precision is low. Reducing noise (per-KPI thresholds, suppressing always-noisy KPIs,
  requiring agreement across signals) is the next step.
- **Loose matching for slow database faults.** Overlap matching can credit a long incident that started well before the
  fault: the DB connection-limit fault matched an incident on `db_007` that began 128 minutes earlier.
- **One day only.** The full pipeline (`batch_full_pipeline_all_days.py`) runs over every day, but only this day's
  outputs are committed as demo data.

## How to run (local)
1) Install deps  
   `pip install -r requirements.txt`

2) Run pipeline (optional)  
   `python src/batch_full_pipeline_all_days.py`  
   `python src/batch_run_all_days.py`

3) Run dashboard  
   `streamlit run app.py`

## Notes
- Dataset files are not included in the repo. The dashboard runs on the committed `demo_data/` without them.
- The pipeline scripts in `src/` point at a local dataset folder (`DATA_ROOT`); change it to wherever you unpack the AIOps Challenge 2020 data.
- Outputs are generated locally under `outputs/`.
