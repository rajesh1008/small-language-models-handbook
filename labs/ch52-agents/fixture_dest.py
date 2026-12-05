class ScriptedDest:
    def __init__(self, turns: list[str]):
        self.turns = list(turns)

    def __call__(self, messages):
        if not self.turns:
            raise AssertionError("scripted target was called with no turns left")
        return self.turns.pop(0)
