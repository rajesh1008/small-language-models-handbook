class BestOfNProxy:
    """Looks like generate(prompt) -> str. Runs best-of-N plus a scorer. Does not execute tools."""

    def __init__(self, generate, n, score, log=None):
        self.generate = generate
        self.n = n
        self.score = score
        self.log = log if log is not None else []
        self.calls = 0

    def __call__(self, prompt):
        from fieldnote.ttc.best_of_n import best_of_n
        def gen(p):
            self.calls += 1
            return self.generate(p)
        def abort(ranked):
            self.log.append({"event": "abstain", "n": self.n})
            return {"answer": "", "score": 0, "n": self.n, "passed": False, "abstain": True}
        out = best_of_n(gen, prompt, self.n, self.score, abort=abort)
        self.log.append({"event": "result", **{k: out[k] for k in out if k != "answer"}, "answer_len": len(out.get("answer") or "")})
        return out.get("answer") or ""
