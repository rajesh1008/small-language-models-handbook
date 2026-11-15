"""Chapter 3: the same tokenizer charges different document types very different token counts."""
import json

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
samples = {
    "prose note": "The chiller trips on start. Fault code E24. Sarah Collins replaced the contactor "
                  "and tested the unit under load for forty minutes. Unit returned to service.",
    "fault-code table": "| Code | Meaning | Action |\n|---|---|---|\n| E10 | Low suction | Check charge |\n"
                        "| E17 | High head | Clean condenser |\n| E24 | Overcurrent | Test contactor |\n"
                        "| E31 | Sensor open | Replace sensor 7731-B |",
    "JSON record": json.dumps({"work_order": 39937, "depot": "Leeds", "equipment": "chiller",
                               "fault_code": "E24", "minutes": 139, "status": "follow_up"}),
    "part numbers": "7731-B, 7731-C, 8842-A2, 0019-XK, 5520-B7, 3310-QQ, 7731-B, 9902-ZT",
    "French note": "Le refroidisseur se déclenche au démarrage. Code défaut E24. Contacteur remplacé.",
}
print(f"{'document':<18}{'chars':>6}{'tokens':>8}{'chars/token':>13}")
for name, text in samples.items():
    n = len(tok.encode(text))
    print(f"{name:<18}{len(text):>6}{n:>8}{len(text) / n:>13.2f}")
