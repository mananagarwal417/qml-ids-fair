# Data sources (raw data are NOT committed)

Fill in the download date, the exact files, and the licence text you accepted. Run `make data` to record SHA-256 checksums.

## CSE-CIC-IDS2018  (Sharafaldin et al., ICISSP 2018, doi 10.5220/0006639801080116)
Page: https://www.unb.ca/cic/datasets/ids-2018.html (hosted on AWS Open Data; follow the page's instructions).
Use the *Processed Traffic Data for ML Algorithms* CSVs (one per capture day) -> `data/raw/cic_ids2018/*.csv`.
Check on your copy (loader handles these, but verify): repeated header rows inside a file, `Infinity`/`NaN` in rate columns,
timestamp format (edit `CIC_TIME_FORMATS` in `src/qidsfair/data.py` if needed), one file with extra identifier columns.
Downloaded on: ________  Files: ________  Licence/terms: ________
Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv
Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv
Friday-16-02-2018_TrafficForML_CICFlowMeter.csv
Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv
Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv
Friday-02-03-2018_TrafficForML_CICFlowMeter.csv
## UNSW-NB15  (Moustafa & Slay, MilCIS 2015, doi 10.1109/MilCIS.2015.7348942)
Page: https://research.unsw.edu.au/projects/unsw-nb15-dataset
Use the four raw CSVs `UNSW-NB15_1.csv ... UNSW-NB15_4.csv` (headerless, 49 columns, contain start time `Stime`) and `NUSW-NB15_features.csv`
-> `data/raw/unsw_nb15/`. The ready-made *training/testing* partition has no timestamps and cannot be used for a time-ordered split.
**Verify** `UNSW_COLUMNS` in `src/qidsfair/data.py` against `NUSW-NB15_features.csv` (names/order) before the first run.
Downloaded on: ________  Files: ________  Licence/terms: ________

Decisions recorded for the report: IP addresses, ports, start/end times and `attack_cat` (for the binary task) are never features.
