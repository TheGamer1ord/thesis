# Thesis stage 1: centralized detector

Open `centralized/HOW_THE_FILES_CONNECT.txt` first. That file is the map.

Each dataset has its own download file and its own prepare file. Training is shared (`run_one_dataset.py`).

## How to run

From this folder, in PowerShell:

```powershell
.\.venv\Scripts\activate
python centralized\run_centralized.py      # UNSW-NB15 (main)
python centralized\run_cicids2017.py       # CICIDS2017
python centralized\run_ton_iot.py          # NF-ToN-IoT-v2
python centralized\view_alerts.py          # HTML alerts for UNSW
python demo\run_demo.py                    # judge live: Ask the model (not wifi)
```

The demo scores official test rows. Read `demo/HOW_THE_DEMO_WORKS.txt`.
Ask the model runs a real forward pass. It is not campus wifi.

Quote attack F1 and the false positive rate from `results/centralized_metrics.csv` (UNSW) and `results/cicids2017/` / `results/nf_ton_iot/` for the other two.
