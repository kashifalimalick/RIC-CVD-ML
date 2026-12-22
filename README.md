# RIC-CVD-ML

Machine Learning-Based Classification and Visualization of Cardiovascular Disease Data

BS Bioinformatics, Group 4, Quaid-i-Azam University, Islamabad. Hospital collaboration with Rawalpindi Institute of Cardiology (RIC), as reported by the team.

## Project overview
Python-based cleaning, exploratory visualization, mortality analysis and MI versus non-MI classification.

| Dataset measure | Reported count |
|---|---:|
| Admission records | 1,074 |
| Unique patients | 905 |
| Death records | 2,896 |
| MI records | 960 |
| Non-MI records | 114 |

## Run locally
Python 3.10+.
```bash
pip install -r requirements.txt
python ric_cvd_simple.py --research Research_Data.xlsx --death Data_of_Death.xlsx --out outputs
```
Optional: --uci heart_disease_uci.csv or --no-ml.

## Limitations and privacy
The first 920 records reportedly match UCI values for resting BP, cholesterol and ST depression at identical row positions. Verify provenance before interpreting ML results. Class imbalance makes accuracy misleading. No patient-level data is distributed. Coded IDs do not guarantee anonymity; keep generated outputs restricted. Academic research only, not for clinical use. Original input workbooks were not available for independent reproduction.

## Contributors
Afshan Shabbir, Ahsan Habib, Kashif Ali, Urouje Shereen and Waqas Ahmed. Kashif Ali presented clinical measurements and admission timing.
