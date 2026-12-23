"""Reproduce the Table VIII re-authentication intervals (analytical, not measured)."""
import math
from lzt_msa_checks import Q

def interval(theta, p, c=0.9, n=0):
    """Minutes after interactive login until S(t) falls below theta."""
    a_min = (theta / math.exp(-Q.kappa * n) - Q.wp * p - Q.wc * c) / Q.wa
    if a_min > 1:
        return None
    return -Q.tau_min * math.log(a_min)

CASES = [
    ("Class B p=0.8, M-class", Q.theta_M, 0.8, 0),
    ("Class C p=0.6, M-class", Q.theta_M, 0.6, 0),
    ("Class B p=0.8, H-class", Q.theta_H, 0.8, 0),
    ("Class B p=0.8, M-class, one event", Q.theta_M, 0.8, 1),
    ("Class C p=0.6, M-class, one event", Q.theta_M, 0.6, 1),
]

for name, theta, p, n in CASES:
    t = interval(theta, p, n=n)
    window = 30 if n else 60  # one event lasts W = 30 min
    print(f"{name}: interval={t:.1f} min, prompts={window / t:.2f} per {window} min")

# Longest key-renewal gap that keeps a dedicated Class B session at theta_M
a_min = (Q.theta_M - Q.wp * 0.8 - Q.wc * 0.9) / Q.wa
print(f"Maximum key-renewal gap: {-Q.tau_min * math.log(a_min / Q.lam):.1f} min")
