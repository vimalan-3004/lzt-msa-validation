import csv
import math
from dataclasses import dataclass
from pathlib import Path


# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

@dataclass
class Params:
    wa: float = 0.45
    wp: float = 0.25
    wc: float = 0.30

    tau_min: float = 30.0
    tsil_min: float = 240.0

    lam: float = 0.5
    kappa: float = 0.3

    c0: float = 0.9
    m: float = 5.0

    pcap: float = 0.6

    theta_L: float = 0.40
    theta_M: float = 0.60
    theta_H: float = 0.75

    pi_L: float = 0.0
    pi_M: float = 0.5
    pi_H: float = 0.7

    fR_max: float = 0.2


Q = Params()


# ============================================================
# 2. PARAMETER VALIDATION
# ============================================================

def validate_params(q):
    weights = [q.wa, q.wp, q.wc]

    if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("Trust weights must sum to 1.")

    if any(w < 0 or w > 1 for w in weights):
        raise ValueError("Weights must be between 0 and 1.")

    bounded = [
        q.lam, q.c0, q.pcap,
        q.theta_L, q.theta_M, q.theta_H,
        q.pi_L, q.pi_M, q.pi_H, q.fR_max
    ]

    if any(x < 0 or x > 1 for x in bounded):
        raise ValueError("Probability and threshold parameters must be in [0,1].")

    if q.tau_min <= 0:
        raise ValueError("tau must be positive.")

    if q.tsil_min < 0:
        raise ValueError("Silent-renewal expiry cannot be negative.")

    if q.m <= 0:
        raise ValueError("m must be positive.")

    if q.kappa < 0:
        raise ValueError("kappa cannot be negative.")

    if not (q.theta_L <= q.theta_M <= q.theta_H):
        raise ValueError("Trust thresholds must be ordered.")

    if not (q.pi_L <= q.pi_M <= q.pi_H):
        raise ValueError("Posture thresholds must be ordered.")


# ============================================================
# 3. POSTURE SCORE
# ============================================================

def posture_score(pA, pR, fR, q):
    for value in (pA, pR, fR):
        if not 0 <= value <= 1:
            raise ValueError("Posture inputs must be between 0 and 1.")

    # A and R are disjoint groups, and both use N as denominator.
    if pA > (1 - fR) + 1e-9:
        raise ValueError("pA cannot exceed 1 - fR.")

    if pR > fR + 1e-9:
        raise ValueError("pR cannot exceed fR.")

    return pA + min(pR, q.pcap * fR)


# ============================================================
# 4. FLOW CONSISTENCY
# ============================================================

def flow_consistency(F_in, F, q):
    if F < 0:
        raise ValueError("F cannot be negative.")

    if F_in < 0 or F_in > F:
        raise ValueError("F_in must be between 0 and F.")

    return (F_in + q.m * q.c0) / (F + q.m)


# ============================================================
# 5. RECENCY SCORE WITH SILENT-RENEWAL EXPIRY
# ============================================================

def recency(age_auth_min, age_key_min=None,
            allow_silent=False, q=None):

    if q is None:
        raise ValueError("Model parameters must be supplied.")

    if age_auth_min < 0:
        raise ValueError("Authentication age cannot be negative.")

    interactive = math.exp(-age_auth_min / q.tau_min)

    silent_credit_valid = (
        allow_silent
        and age_key_min is not None
        and age_key_min >= 0
        and age_auth_min <= q.tsil_min
    )

    if silent_credit_valid:
        silent = q.lam * math.exp(-age_key_min / q.tau_min)
        return max(interactive, silent)

    return interactive


# ============================================================
# 6. TRUST SCORE
# ============================================================

def trust_score(a, p, c, n_events, q):
    if any(x < 0 or x > 1 for x in (a, p, c)):
        raise ValueError("a, p and c must be between 0 and 1.")

    if n_events < 0 or int(n_events) != n_events:
        raise ValueError("Event count must be a non-negative integer.")

    h = math.exp(-q.kappa * n_events)

    S = h * (
        q.wa * a
        + q.wp * p
        + q.wc * c
    )

    return h, S


# ============================================================
# 7. RESOURCE-CLASS THRESHOLDS
# ============================================================

def get_thresholds(resource_class, q):
    thresholds = {
        "L": (q.theta_L, q.pi_L),
        "M": (q.theta_M, q.pi_M),
        "H": (q.theta_H, q.pi_H)
    }

    if resource_class not in thresholds:
        raise ValueError("Resource class must be L, M or H.")

    return thresholds[resource_class]


# ============================================================
# 8. ACCESS DECISION
# ============================================================

def decision(S, a, h, p, fR, resource_class, q):
    theta, pi = get_thresholds(resource_class, q)

    # Posture gate
    if p < pi:
        return "DENY_POSTURE", None

    if resource_class == "H" and fR > q.fR_max:
        return "DENY_POSTURE", None

    # Step-up score
    S_star = S + q.wa * h * (1 - a)

    # Equation 7
    if S >= theta:
        return "ALLOW", S_star

    elif S_star >= theta:
        return "STEP_UP", S_star

    else:
        return "DENY", S_star


# ============================================================
# 9. ILLUSTRATIVE CASES
# ============================================================

def run_checks(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        {
            "name": "M_example_20min",
            "age": 20.0,
            "key_age": 0.0,
            "pA": 0.0,
            "pR": 1.0,
            "fR": 1.0,
            "c": 0.9,
            "n": 0,
            "resource_class": "M"
        },
        {
            "name": "H_attested_20min",
            "age": 20.0,
            "key_age": 0.0,
            "pA": 0.8,
            "pR": 0.0,
            "fR": 0.2,
            "c": 0.9,
            "n": 0,
            "resource_class": "H"
        },
        {
            "name": "H_self_reported_20min",
            "age": 20.0,
            "key_age": 0.0,
            "pA": 0.0,
            "pR": 1.0,
            "fR": 1.0,
            "c": 0.9,
            "n": 0,
            "resource_class": "H"
        }
    ]

    rows = []

    for case in cases:
        p = posture_score(
            case["pA"],
            case["pR"],
            case["fR"],
            Q
        )

        a = recency(
            case["age"],
            case["key_age"],
            allow_silent=True,
            q=Q
        )

        h, S = trust_score(
            a,
            p,
            case["c"],
            case["n"],
            Q
        )

        result, S_star = decision(
            S,
            a,
            h,
            p,
            case["fR"],
            case["resource_class"],
            Q
        )

        rows.append({
            "case": case["name"],
            "age_auth_min": case["age"],
            "a": a,
            "p": p,
            "c": case["c"],
            "n_events": case["n"],
            "h": h,
            "S": S,
            "S_star": S_star,
            "resource_class": case["resource_class"],
            "decision": result,
            "input_status": "illustrative_assumption_not_observed"
        })

    case_file = output_dir / "illustrative_equation_checks.csv"

    with case_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Illustrative equation cases generated.")


# ============================================================
# 10. DETERMINISTIC TIME SWEEP
# ============================================================

def run_time_sweep(output_dir):

    rows = []

    p = 0.8
    c = 0.9
    n = 0
    fR = 0.2

    scenarios = {
        "no_silent_renewal": lambda age: float(age),
        "silent_renewal_every_60min": lambda age: float(age % 60)
    }

    for scenario_name, key_age_function in scenarios.items():

        for age in range(0, 301):

            key_age = key_age_function(age)

            a = recency(
                age_auth_min=float(age),
                age_key_min=key_age,
                allow_silent=True,
                q=Q
            )

            h, S = trust_score(a, p, c, n, Q)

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
                "scenario": scenario_name,
                "age_auth_min": age,
                "age_key_min": key_age,
                "a": a,
                "p": p,
                "c": c,
                "n_events": n,
                "h": h,
                "S": S,
                "S_star": S_star,
                "H_class_decision": result,
                "input_status": "deterministic_equation_sweep_not_observed"
            })

    sweep_file = output_dir / "deterministic_time_sweep.csv"

    with sweep_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Two-scenario deterministic time sweep generated.")


# ============================================================
# 11. BASIC UNIT TESTS
# ============================================================

def run_unit_tests():
    validate_params(Q)

    # Weights sum to one
    assert math.isclose(Q.wa + Q.wp + Q.wc, 1.0)

    # Flow consistency with no observed flows
    assert math.isclose(
        flow_consistency(0, 0, Q),
        Q.c0
    )

    # All self-reported posture is capped
    assert math.isclose(
        posture_score(0, 1, 1, Q),
        Q.pcap
    )

    # All-attested example
    assert math.isclose(
        posture_score(0.8, 0, 0.2, Q),
        0.8
    )

    # Invalid group composition must be rejected
    try:
        posture_score(0.6, 0, 1.0, Q)
        raise AssertionError("Invalid posture input was not rejected.")
    except ValueError:
        pass

    # Interactive recency at zero age
    assert math.isclose(
        recency(0, q=Q),
        1.0
    )

    # Silent credit is active before expiry
    before_expiry = recency(
        239,
        age_key_min=0,
        allow_silent=True,
        q=Q
    )

    assert math.isclose(before_expiry, 0.5)

    # Silent credit is inactive after expiry
    after_expiry = recency(
        241,
        age_key_min=0,
        allow_silent=True,
        q=Q
    )

    assert math.isclose(
        after_expiry,
        math.exp(-241 / Q.tau_min)
    )

    # Trust score at maximum inputs
    h, S = trust_score(1, 1, 1, 0, Q)

    assert math.isclose(h, 1.0)
    assert math.isclose(S, 1.0)

    print("All basic unit tests passed.")


# ============================================================
# 12. MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 65)
    print("LZT-MSA EQUATION CONSISTENCY AND VALIDATION CHECKS")
    print("=" * 65)

    run_unit_tests()

    output_directory = Path(__file__).resolve().parent / "outputs"

    run_checks(output_directory)
    run_time_sweep(output_directory)

    print("\nGenerated output files:")
    print(output_directory / "illustrative_equation_checks.csv")
    print(output_directory / "deterministic_time_sweep.csv")

    print("\nIMPORTANT:")
    print("These are equation-level computational checks.")
    print("They do not validate the model's scientific suitability,")
    print("security claims, assumptions, or previous manuscript results.")
