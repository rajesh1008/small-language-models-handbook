# Chapter 42 inference helpers

`estimate_time.py` adds TTFT, TPOT, output tokens, and overhead. It is not a dest measurement unless you pass a dest and do not mix dest labels.

`canary_42a.py` checks the textbook example (1,050 ms pass, 600 ms TTFT fail) and a mixed-dest refusal.

Do not start a heavy 135M generate beside the Part IV queue.
