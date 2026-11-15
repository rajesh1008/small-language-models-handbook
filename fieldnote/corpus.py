"""A deterministic synthetic corpus of Harrow Field Services maintenance notes.

Everything here is invented: equipment, fault codes, depots and people.
It gives Sparrow a small, domain-specific text to learn from on a CPU.
"""
import random

EQUIPMENT = ["traction lift", "hydraulic lift", "rooftop unit", "chiller", "air handler",
             "heat pump", "escalator", "boiler", "split system", "cooling tower"]
PARTS = ["door operator", "contactor", "compressor", "condenser fan", "expansion valve",
         "drive belt", "pressure switch", "landing sensor", "control board", "thermostat",
         "brake coil", "relief valve", "filter bank", "pump seal", "encoder"]
SYMPTOMS = ["trips on start", "runs but does not cool", "stops between floors", "short cycles",
            "makes a grinding noise", "shows low suction pressure", "doors reopen repeatedly",
            "overheats after an hour", "leaks oil at the base", "will not reset"]
ACTIONS = ["replaced the {p}", "cleaned and tested the {p}", "tightened the terminals on the {p}",
           "recalibrated the {p}", "ordered a new {p}", "isolated power and inspected the {p}"]
DEPOTS = ["Leeds", "Columbus", "Bradford", "Dayton"]
CODES = ["E{:02d}".format(i) for i in range(10, 60, 7)]
NAMES = ["Sarah Collins", "Tom Barker", "Priya Shah", "Mike Donnelly", "Emma Hughes",
         "Jake Turner", "Laura Price", "Dan Whitfield"]


def note(rng: random.Random) -> str:
    eq, part, sym = rng.choice(EQUIPMENT), rng.choice(PARTS), rng.choice(SYMPTOMS)
    act = rng.choice(ACTIONS).format(p=part)
    code = rng.choice(CODES)
    depot, tech = rng.choice(DEPOTS), rng.choice(NAMES)
    mins = rng.randint(20, 240)
    status = rng.choice(["Unit returned to service.", "Follow-up visit booked.",
                         "Awaiting parts.", "Customer advised to monitor."])
    return (f"Work order {rng.randint(10000, 99999)} ({depot}). The {eq} {sym}. "
            f"Fault code {code}. {tech} {act} in {mins} minutes. {status}\n")


def build_corpus(n_notes: int = 4000, seed: int = 7) -> str:
    rng = random.Random(seed)
    return "".join(note(rng) for _ in range(n_notes))


if __name__ == "__main__":
    text = build_corpus()
    print(len(text), "characters")
    print(text[:400])
