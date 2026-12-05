#!/usr/bin/env python3
"""Inline the model and the metrics into one self-contained page -> demo/index.html"""
import json, os

tpl = open("demo/template.html", encoding="utf-8").read()
model = open("demo/model.json", encoding="utf-8").read()
metrics = json.load(open("reports/metrics.json"))
slim = {"by_findings": {k: {"top1": v["top1"], "top3": v["top3"]}
                        for k, v in metrics["by_findings"].items()},
        "full": {"top1": metrics["full"]["top1"], "top3": metrics["full"]["top3"]}}
html = tpl.replace("__MODEL_JSON__", model).replace("__METRICS_JSON__", json.dumps(slim))
open("demo/index.html", "w", encoding="utf-8").write(html)
print(f"wrote demo/index.html ({os.path.getsize('demo/index.html')/1024:.0f} KB)")
