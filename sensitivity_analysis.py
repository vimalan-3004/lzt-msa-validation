import csv
from pathlib import Path
from dataclasses import replace

from lzt_msa_checks import Q, recency, trust_score, decision

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Baseline operating scenario
BASELINE = {
    "age_auth_min": 20.0,
    "age_key_min": 10.0,
    "p": 0.8,
    "c": 0.9,
    "n_events": 1,
    "fR": 0.2,
    "resource_class": "H"
}

# Change one parameter at a time.
experiments = {
    "tau_min": [15.0, 30.0, 45.0, 60.0],
    "lam": [0.25, 0.50, 0.75],
    "kappa": [0.10, 0.30, 0.50],
    "p": [0.60, 0.70, 0.80, 0.90],
    "c": [0.60, 0.70, 0.80, 0.90]
}

rows = []

for parameter, values in experiments.items():

    for value in values:

        if parameter in ("p", "c"):
            q = Q
            scenario = dict(BASELINE)
            scenario[parameter] = value
        else:
            q = replace(Q, **{parameter: value})
            scenario = dict(BASELINE)

        a = recency(
            scenario["age_auth_min"],
            scenario["age_key_min"],
            allow_silent=True,
            q=q
        )

        h, S = trust_score(
            a,
            scenario["p"],
            scenario["c"],
            scenario["n_events"],
            q
        )

        result, S_star = decision(
            S,
            a,
            h,
            scenario["p"],
            scenario["fR"],
            scenario["resource_class"],
            q
        )

        rows.append({
            "varied_parameter": parameter,
            "parameter_value": value,
            "age_auth_min": scenario["age_auth_min"],
            "age_key_min": scenario["age_key_min"],
            "a": a,
            "p": scenario["p"],
            "c": scenario["c"],
            "n_events": scenario["n_events"],
            "h": h,
            "S": S,
            "S_star": S_star,
            "resource_class": scenario["resource_class"],
            "decision": result,
            "input_status": "deterministic_sensitivity_assumption"
        })

output_file = output_dir / "sensitivity_analysis.csv"

with output_file.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("=" * 65)
print("LZT-MSA ONE-AT-A-TIME SENSITIVITY ANALYSIS")
print("=" * 65)

for parameter in experiments:
    print(f"\nPARAMETER: {parameter}")

    for row in rows:
        if row["varied_parameter"] == parameter:
            print(
                f"Value={row['parameter_value']:>5} | "
                f"a={row['a']:.5f} | "
                f"h={row['h']:.5f} | "
                f"S={row['S']:.5f} | "
                f"S*={row['S_star']} | "
                f"Decision={row['decision']}"
            )

print("\nSensitivity analysis completed.")
print(f"CSV saved to: {output_file.resolve()}")
print("All inputs are deterministic assumptions, not observations.")
