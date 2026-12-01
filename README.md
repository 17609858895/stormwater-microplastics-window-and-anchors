# Detection windows and local anchoring for stormwater microplastic concentrations

Retrieve the original DURUM workbook through https://doi.org/10.1038/s41597-026-07137-y and put Urban_Runoff_MP_Database (2018-2024).xlsx under data/. Working tables and outputs are created locally.

## Setup and execution

Use Python 3.12 and install the packages in requirements.txt. The numbered programs below run in order. Unnumbered modules supply shared loading, model and validation routines.

```sh
python -m pip install -r requirements.txt
python scripts/01_clean_data.py
python scripts/03_level_models_fewshot.py
python scripts/04_alpha_harmonisation_risk.py
python scripts/06_ceiling_design_unified.py
python scripts/11_paired_anchors.py
```

Only the analysis code is distributed in this repository. Cite the primary data release and respect the terms on its landing page.
