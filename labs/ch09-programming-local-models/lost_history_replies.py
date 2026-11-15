"""Chapter 9: what did the model say when it got the long-shift question wrong? (num_ctx 8192, fits)"""
import sys
from lab_lost_history import FILLER, FOLLOW_SHIFT, JOBS, SYSTEM, ask, shift

for j in JOBS[:4]:
    msgs = [{"role": "system", "content": SYSTEM}] + shift(j, 60) + [
        {"role": "user", "content": FOLLOW_SHIFT.format(depot=j["truth"]["depot"])}]
    reply, pt = ask(msgs, 8192)
    later = [i + 2 for i, f in enumerate(FILLER) if f["truth"]["part"].lower() in reply.lower()]
    print(f"truth: {j['truth']['part']!r:<22} reply: {reply.strip()[:70]!r}\n   matches part of later job(s) #: {later[:6]}", flush=True)
