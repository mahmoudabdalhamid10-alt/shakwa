"""Load the exported model and score a patient described by finding codes.

    from shakwa import load_model, predict
    m = load_model("demo/model.json")
    predict(m, ["E_91", "E_201", "E_66"], age=45, sex="M")
    # -> [('Pneumonia', 0.92), ('Tuberculosis', 0.077), ...]

demo/index.html does exactly the same arithmetic in JavaScript.
"""
import json
import numpy as np


def load_model(path="demo/model.json"):
    d = json.load(open(path, encoding="utf-8"))
    return {
        "features": d["features"],
        "conditions": d["conditions"],
        "index": {f["name"]: i for i, f in enumerate(d["features"])},
        "coef": np.asarray(d["coef"], dtype=np.float32),
        "intercept": np.asarray(d["intercept"], dtype=np.float32),
        "temperature": float(d["model"]["temperature"]),
    }


def encode(model, findings, age=45, sex="M"):
    x = np.zeros(len(model["features"]), dtype=np.float32)
    unknown = []
    for f in findings:
        i = model["index"].get(f)
        if i is None:
            unknown.append(f)
        else:
            x[i] = 1.0
    x[model["index"]["age"]] = min(float(age), 110) / 100.0
    x[model["index"]["sex"]] = 1.0 if str(sex).upper().startswith("M") else 0.0
    return x, unknown


def predict(model, findings, age=45, sex="M", top_k=5):
    x, unknown = encode(model, findings, age, sex)
    z = (model["coef"] @ x + model["intercept"]) / model["temperature"]
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    order = np.argsort(-p)[:top_k]
    out = [(model["conditions"][i]["name"], float(p[i])) for i in order]
    return (out, unknown) if unknown else out
