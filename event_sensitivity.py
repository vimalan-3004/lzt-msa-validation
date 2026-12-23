import csv
from pathlib import Path

from lzt_msa_checks import Q, recency, trust_score, decision

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

rows = []

# Fixed baseline assumptions
age = 20.0
key_age = 10.0
p = 0.8
c = 0.9
fR = 0.2

a = recency(
    age,
    key_age,
    allow_silent=True,
    q=Q
)

for n_events in range(0, 11):

    h, S = trust_score(
        a,
        p,
        c,
        n_events,
        Q
    )

    result, S_star = decision(
        S,
        a,
        h,
        p,
        fR,
        "H",
        Q
    )

    rows.append({
        "anomalous_events": n_events,
        "authentication_score": a,
        "posture_score": p,
        "flow_consistency": c,
        "penalty_factor": h,
        "trust_score": S,
        "step_up_score": S_star,
        "decision": result,
        "input_status": "deterministic_assumption"
    })

output_file = output_dir / "event_sensitivity.csv"

with output_file.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("=" * 60)
print("ANOMALOUS EVENT SENSITIVITY ANALYSIS")
print("=" * 60)

for row in rows:
    print(
        f"Events={row['anomalous_events']:2} | "
        f"h={row['penalty_factor']:.6f} | "
        f"S={row['trust_score']:.6f} | "
        f"S*={row['step_up_score']:.6f} | "
        f"Decision={row['decision']}"
    )

print("\nSaved:", output_file.resolve())
