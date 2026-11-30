"""Rerun only the GA rows of the HPO table after the Nov 2 course fixes to ga.py, then rebuild the table."""
import json
import hpo
hpo.OUT.mkdir(parents=True, exist_ok=True)
hpo.DATA = hpo.data()
path = hpo.OUT / "results.json"
rows = [r for r in json.loads(path.read_text()) if r["method"] != "GA (binary)"]
for seed in (0, 1, 2):
    rows.append(hpo.run_ga(seed))
    path.write_text(json.dumps(rows, indent=1))
order = ["Baseline 64-64", "KT Random", "KT Hyperband", "KT Bayesian", "ES(1+1) 1/5", "GA (binary)"]
rows.sort(key=lambda r: (r["seed"], order.index(r["method"])))
path.write_text(json.dumps(rows, indent=1))
hpo.table(rows)
