from itertools import count

from .schedule import Request, Timing, assemble

PROMPT = 512
OUTPUT = 64


def sweep(n, fraction, timing=Timing()):
    fresh = count()
    head = tuple(next(fresh) for _ in range(int(PROMPT * fraction)))
    units = []
    for _ in range(n):
        prompt = head + tuple(next(fresh) for _ in range(PROMPT - len(head)))
        units.append([Request(("all",), prompt, (tuple(next(fresh) for _ in range(OUTPUT)),))])
    later = PROMPT * timing.prefill_us + timing.step_us
    return assemble(units, n, 0, timing, arrivals=[0] + [later] * (n - 1))
