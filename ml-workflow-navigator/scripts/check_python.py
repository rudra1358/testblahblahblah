"""Syntax-check (and optionally execute) Python snippets from the content files.
usage: python check_python.py snippets.json [--run]
snippets.json: {"topic-id": "code", ...}
Prints a JSON report: {"syntax": {id: err}, "runtime": {id: err}, "skipped": [ids]}"""
import ast, json, subprocess, sys, tempfile, os, importlib.util

data = json.load(open(sys.argv[1]))
run = '--run' in sys.argv
report = {"syntax": {}, "runtime": {}, "skipped": [], "ran": 0}
for tid, code in data.items():
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        report["syntax"][tid] = f"line {e.lineno}: {e.msg}"
        continue
    if not run:
        continue
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split('.')[0])
    if any(importlib.util.find_spec(m) is None for m in mods) or 'uvicorn' in code or 'app.run(' in code or 'joblib.load(' in code and 'joblib.dump(' not in code:
        report["skipped"].append(tid)
        continue
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'snippet.py')
        open(f, 'w').write(code)
        try:
            r = subprocess.run([sys.executable, f], cwd=d, capture_output=True, text=True, timeout=90,
                               env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONWARNINGS': 'ignore', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            report["ran"] += 1
            if r.returncode != 0:
                report["runtime"][tid] = (r.stderr.strip().splitlines() or ['?'])[-1][:300]
        except subprocess.TimeoutExpired:
            report["runtime"][tid] = 'timeout (>90s)'
print(json.dumps(report))
