# -*- coding: utf-8 -*-
"""Score a model straight on the cached test subsets without storing probabilities.

Used for the boosted model, whose predict pass is expensive: top-1 and top-3 do
not depend on the temperature, so skipping validation costs nothing for ranking.
"""
import json, os, sys
import numpy as np
import bench_common as bc
from bench_models import MODELS

name = sys.argv[1]
m = MODELS[name.split("_")[0]].load(os.path.join(bc.BENCH, "state", name))
S = bc.load_subsets("test")
y = S["y"]
res = {}
for k in ["full"] + list(bc.KS):
    z = np.vstack([m.logits(S[k][s:s + 20000], S["age"][s:s + 20000],
                            S["sex"][s:s + 20000])
                   for s in range(0, S[k].shape[0], 20000)])
    P = bc.softmax(z)
    res[str(k)] = {"top1": bc.topk_hit(P, y, 1), "top3": bc.topk_hit(P, y, 3),
                   "top5": bc.topk_hit(P, y, 5)}
    print(k, round(res[str(k)]["top1"], 4), flush=True)
json.dump({"model": name, "by_findings": res}, open(os.path.join(bc.BENCH, f"direct_{name}.json"), "w"), indent=1)
print("wrote", f"direct_{name}.json")
