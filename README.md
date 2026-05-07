# GraphRAG Link Prediction Starter

Starter implementation for link prediction on the SNAP Wikipedia Vote Network.

## Quick start

1. Create a virtual environment and install dependencies:
   - `python -m venv .venv`
   - `source .venv/bin/activate`
   - `pip install -r requirements.txt`
2. Download `wiki-Vote.txt.gz` from SNAP and unzip to `data/raw/wiki-Vote.txt`.
3. Run experiment:
   - `python run_experiment.py --data-path data/raw/wiki-Vote.txt --k-values 10 --seeds 42 43 44`

## Output

Results are saved to `results/metrics.csv`.
