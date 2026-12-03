# Run TDS Version 4.6

```bash
conda create -n tds-v46 python=3.12 -y
conda activate tds-v46
pip install numpy pandas scipy matplotlib tabulate
python tds_v46_analysis.py --raw cela_data.csv --true cela_true_data.csv --out outputs
```

The primary temperature baseline is the trailing 24-hour rolling mean; 12 h and 48 h are sensitivity checks.
