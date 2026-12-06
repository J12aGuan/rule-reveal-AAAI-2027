"""Run our J2 split evaluation on Nicholas's fold assignment. Usage: python analysis/j2_on_nicholas_folds.py <nicholas_packet>/J2/deployment_folds.csv"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'analysis')); sys.path.insert(0, str(ROOT / 'supplementary/benchmark_pipeline/src'))
from split_evaluation import run_split
from input_export import load_inputs
ours = pd.read_csv(ROOT / 'results/rebuttal_20261027/deployment_folds.csv', dtype=str, keep_default_na=False)
his = pd.read_csv(sys.argv[1], dtype=str)
half = {(r.domain, t): r.half for r in his.itertuples() for t in r.templates.split('|')}
folds = ours.copy(); folds['half'] = [half[(d, t)] for d, t in zip(folds.domain, folds.template_id)]; folds['task_seed'] = 'nicholas_assignment'
out = ROOT / 'results/nicholas_verification/j2_on_his_folds'; out.mkdir(parents=True, exist_ok=True)
folds.to_csv(out / 'deployment_folds.csv', index=False)
run_split(load_inputs(ROOT / 'supplementary', ROOT / 'cache/export'), out, folds, progress=lambda l: None)
print('done')
