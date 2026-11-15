"""Chapter 9 lab: the model forgets, twice.

Failure 1: a client that sends only the latest message. Failure 2: a long shift whose history
outgrows num_ctx, so the runtime silently drops the oldest tokens, system prompt included.
Recovery: resend history within a token budget, with the job's facts pinned. Needs `ollama serve`.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.history import History  # noqa: E402
from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.messages import make_messages  # noqa: E402

MODEL = "qwen3-0.6b-local"
SYSTEM = "You are Fieldnote, Harrow's dispatch assistant. Be brief. End every reply with the tag [FN]."
JOBS = make_messages(10, seed=21)
FILLER = make_messages(60, seed=22)          # the rest of a busy shift


def ask(messages, num_ctx):
    r = chat(MODEL, messages, options={"temperature": 0, "num_ctx": num_ctx, "num_predict": 60,
                                      "num_thread": 2}, timeout=600)
    return r.text, r.prompt_tokens


def check(reply, job):
    t = job["truth"]
    return t["part"].lower() in reply.lower(), "[FN]" in reply


def run(name, build, num_ctx):
    right = tagged = 0
    ptoks = []
    for job in JOBS:
        msgs = build(job)
        reply, pt = ask(msgs, num_ctx)
        ok, tag = check(reply, job)
        right, tagged = right + ok, tagged + tag
        ptoks.append(pt)
    print(f"{name:<34}{right:>4}/10{tagged:>6}/10{min(ptoks):>8}{max(ptoks):>8}", flush=True)


FOLLOW = "Which part did the technician replace on that job? Answer in a few words."
ACK = "Logged. [FN]"

def first_turns(job):
    return [{"role": "user", "content": "New job: " + job["text"]}, {"role": "assistant", "content": ACK}]

def shift(job, n):
    turns = first_turns(job)
    for f in FILLER[:n]:
        turns += [{"role": "user", "content": "New job: " + f["text"]}, {"role": "assistant", "content": ACK}]
    return turns

FOLLOW_SHIFT = "Go back to the first job of this shift, at {depot}: which part was replaced? Answer in a few words."

if __name__ == "__main__":
    print(f"{'client behaviour':<34}{'right':>9}{'[FN]':>7}{'min tok':>8}{'max tok':>8}")
    sys_msg = [{"role": "system", "content": SYSTEM}]
    SHIFT = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    if "--long-only" not in sys.argv:
      run("stateless (latest message only)", lambda j: sys_msg + [{"role": "user", "content": FOLLOW}], 2048)
      run("full history, short conversation", lambda j: sys_msg + first_turns(j) + [{"role": "user", "content": FOLLOW}], 2048)
    long = lambda j: sys_msg + shift(j, SHIFT) + [{"role": "user", "content": FOLLOW_SHIFT.format(depot=j["truth"]["depot"])}]  # noqa: E731
    run("long shift, num_ctx 8192 (fits)", long, 8192)
    run("long shift, num_ctx 2048 (overflow)", long, 2048)

    def budgeted(j):
        h = History(SYSTEM, budget=600)
        h.pin(f"First job of the shift, extracted record: {json.dumps(j['truth'])}")
        for t in shift(j, SHIFT):
            h.add(t["role"], t["content"])
        h.add("user", FOLLOW_SHIFT.format(depot=j["truth"]["depot"]))
        return h.messages()
    run("long shift, budget 600 + pinned record", budgeted, 2048)
