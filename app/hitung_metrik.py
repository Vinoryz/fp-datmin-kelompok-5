"""Hitung metrik validation model aplikasi -> models/app_metrics.json. Jalankan ulang bila models/ berubah.

    python app/hitung_metrik.py
"""
import json

import core
from common import LABEL, evaluate, load_split, prepare

va = prepare(load_split("val"))
y = va[LABEL].to_numpy()
out = {k: {m: float(v) for m, v in evaluate(y, core.load_model(k).predict_proba(va)[:, 1]).items()}
       for k in core.DEMO_MODELS}
core.METRICS_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: round(v["f1"], 4) for k, v in out.items()}))
