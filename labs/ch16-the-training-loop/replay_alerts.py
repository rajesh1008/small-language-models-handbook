"""Lab 16g: replay Lab 16's instrument trace through the Monitor's alert rules.

Which alert fires first, and how many steps before the first NaN?
"""
import json
from common16 import HERE
from sparrow.train.monitor import Monitor

r = json.loads((HERE / "results-nan.json").read_text())["failure"]
m = Monitor(fp16=True)
first = {}
for step, (loss, tr) in enumerate(zip(r["curve"], r["trace"] + [{}] * 400)):
    alerts = m.log({"step": step, "loss": loss, "max_activation": tr.get("resid", 0.0)})
    for a in alerts:
        kind = a.split(": ", 1)[1].split(" ")[0]
        if kind not in first:
            first[kind] = step
            print(a)
nan = r["summary"]["first_nan_step"]
print(f"first NaN at step {nan}; first alert {min(first.values())} steps in, {nan - min(first.values())} steps of warning")
