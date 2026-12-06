r"""
Certifying that a Lyapunov LMI is infeasible (no certificate exists) with CVXPY.

A single SDP solve can only *report* ``status == INFEASIBLE``.  To actually
*certify* infeasibility we solve the Farkas dual and exhibit explicit
multipliers.  This demo covers both layers, and then shows the limits of the
conclusion.

The strict Lyapunov test (continuous time)
------------------------------------------
    find P  s.t.  P >= I,   A'P + P A <= -eps I.

For a *full* P this is feasible exactly when A is Hurwitz: scaling P up makes
the residual as negative as we like, while an eigenvalue with Re >= 0 makes the
LMI impossible.  So here infeasibility really does mean "no stable solution"
(more precisely: A is unstable or only marginally stable).

The Farkas certificate (continuous time)
----------------------------------------
If the primal above is infeasible, there are W >= 0 and

    S = A W + W A'  >= 0,     trace(S) + eps trace(W) = 1.

Then for any P satisfying the primal constraints,

    0 <= <S, P - I> + <W, -(A'P + P A) - eps I>
      = <S - (A W + W A'), P> - trace(S) - eps trace(W)
      = -1,

a contradiction.  So the pair (W, S) is a short, checkable proof that no P
exists.  Conversely, when a feasible P does exist (stable A), the certificate
SDP is infeasible -- this duality is the core of the demo.

Discrete time uses the same pattern with residual A'PA - P and adjoint
S = A W A' - W.

Dependencies: numpy, cvxpy with an SDP solver (CLARABEL is used here).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

EPS = 1e-3  # required decay margin (continuous) / contraction margin (discrete)


# --------------------------------------------------------------------------- #
# Primal feasibility problem and its Farkas dual
# --------------------------------------------------------------------------- #
def strict_lyapunov_lmi(A, *, discrete=False, eps=EPS):
    """Primal: does a strict Lyapunov certificate exist?

    Continuous:  P >= I,  A'P + P A <= -eps I
    Discrete:    P >= I,  A'PA - P <= -eps I
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    P = cp.Variable((n, n), symmetric=True)
    residual = (A.T @ P @ A - P) if discrete else (A.T @ P + P @ A)
    problem = cp.Problem(
        cp.Minimize(0),
        [P >> np.eye(n), residual << -eps * np.eye(n)],
    )
    return problem, P


def farkas_certificate(A, *, discrete=False, eps=EPS):
    """Dual certificate of infeasibility for :func:`strict_lyapunov_lmi`.

    Find W >= 0 such that S >= 0 and trace(S) + eps trace(W) = 1, where
        S = A W + W A'    (continuous)
        S = A W A' - W    (discrete).
    Feasibility of this problem certifies infeasibility of the primal.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    W = cp.Variable((n, n), symmetric=True)
    S = (A @ W @ A.T - W) if discrete else (A @ W + W @ A.T)
    problem = cp.Problem(
        cp.Minimize(0),
        [W >> 0, S >> 0, cp.trace(S) + eps * cp.trace(W) == 1],
    )
    return problem, W, S


def classify(problem):
    """Translate a CVXPY status into 'feasible' / 'infeasible' / other."""
    if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return "feasible"
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return "infeasible"
    return f"other ({problem.status})"


def _sym(M):
    M = np.asarray(M, dtype=float)
    return (M + M.T) / 2.0


def verify_certificate(A, W, *, discrete=False, eps=EPS):
    """Numerically check the Farkas conditions and the contradiction identity."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    W = _sym(W)
    S = _sym(A @ W @ A.T - W) if discrete else _sym(A @ W + W @ A.T)

    # A random symmetric P is enough to check the algebraic identity: it must
    # hold for *every* P, so no feasible P can exist.
    rng = np.random.default_rng(0)
    P = rng.normal(size=(n, n))
    P = (P + P.T) / 2.0
    residual = (A.T @ P @ A - P) if discrete else (A.T @ P + P @ A)
    contradiction = np.trace(S @ (P - np.eye(n))) + np.trace(W @ (-residual - eps * np.eye(n)))

    return {
        "min_eig_W": float(np.min(np.linalg.eigvalsh(W))),
        "min_eig_S": float(np.min(np.linalg.eigvalsh(S))),
        "normalization": float(np.trace(S) + eps * np.trace(W)),
        "identity": float(contradiction),
    }


# --------------------------------------------------------------------------- #
# Part 1 - read the primal status
# --------------------------------------------------------------------------- #
CASES = [
    ("continuous stable", np.array([[0.0, 1.0], [-2.0, -3.0]]), False),
    ("continuous unstable", np.array([[0.0, 1.0], [3.0, -1.0]]), False),
    ("continuous marginal", np.array([[0.0, 1.0], [-4.0, 0.0]]), False),
    ("discrete stable", np.array([[0.9, 0.1], [0.0, 0.5]]), True),
    ("discrete unstable", np.array([[1.2, 0.0], [0.0, 0.5]]), True),
    ("discrete marginal", np.array([[1.0, 0.0], [0.0, 0.5]]), True),
]


def part1_primal():
    print("=" * 78)
    print("Part 1 - the primal feasibility problem")
    print("=" * 78)
    print(f"Requiring a margin eps = {EPS:g}; 'infeasible' therefore also covers")
    print("systems that are only marginally stable (no strict decay certificate).\n")
    print(f"{'case':24s} {'status':22s} {'answer':12s} details")
    print("-" * 78)

    for name, A, discrete in CASES:
        problem, P = strict_lyapunov_lmi(A, discrete=discrete)
        problem.solve(solver=cp.CLARABEL)
        answer = classify(problem)
        details = ""
        if answer == "feasible":
            Pv = _sym(P.value)
            residual = (A.T @ Pv @ A - Pv) if discrete else (A.T @ Pv + Pv @ A)
            details = (f"min eig(P)={np.min(np.linalg.eigvalsh(Pv)):.2f}, "
                       f"max eig(res)={np.max(np.linalg.eigvalsh(_sym(residual))):+.2e}")
        print(f"{name:24s} {problem.status:22s} {answer:12s} {details}")


# --------------------------------------------------------------------------- #
# Part 2 - certify infeasibility with the Farkas dual
# --------------------------------------------------------------------------- #
def part2_certificate():
    print("\n" + "=" * 78)
    print("Part 2 - Farkas certificate of infeasibility")
    print("=" * 78)
    print("Find W >= 0 with S >= 0 and trace(S) + eps trace(W) = 1,")
    print("where S = A W + W A' (continuous) or S = A W A' - W (discrete).")
    print("If it exists, a feasible P is impossible (see the module docstring).\n")
    print(f"{'case':24s} {'certificate SDP':22s} meaning")
    print("-" * 78)

    results = []
    for name, A, discrete in CASES:
        problem, W, S = farkas_certificate(A, discrete=discrete)
        problem.solve(solver=cp.CLARABEL)
        answer = classify(problem)
        if answer == "feasible":
            meaning = "no P exists (infeasibility certified)"
            results.append((name, A, discrete, W))
        else:
            meaning = "consistent: Part 1 found a feasible P"
        print(f"{name:24s} {problem.status:22s} {meaning}")

    print("\nExact duality: the primal is feasible  <=>  the certificate SDP is infeasible.")

    # Show the certificate numbers for every certified-infeasible case.
    psd_tol = 1e-7
    for name, A, discrete, W in results:
        checks = verify_certificate(A, W.value, discrete=discrete)
        res_name = "A'PA - P" if discrete else "A'P + PA"
        w_ok = "yes" if checks["min_eig_W"] >= -psd_tol else "NO"
        s_ok = "yes" if checks["min_eig_S"] >= -psd_tol else "NO"
        print(f"\nCertificate details for '{name}':")
        print(f"  min eig(W) = {checks['min_eig_W']:+.2e}   PSD within {psd_tol:g}: {w_ok}")
        print(f"  min eig(S) = {checks['min_eig_S']:+.2e}   PSD within {psd_tol:g}: {s_ok}")
        print(f"  trace(S) + eps trace(W) = {checks['normalization']:.6f}  (normalized to 1)")
        print(f"  contradiction identity  = {checks['identity']:+.6f}  (must be -1)")
        print(f"  -> for every P: 0 <= <S,P-I> + <W,-({res_name})-eps I> = -1,")
        print("     so the primal LMI has no solution.")


# --------------------------------------------------------------------------- #
# Part 3 - infeasibility is only as strong as the allowed certificate class
# --------------------------------------------------------------------------- #
def part3_scope():
    print("\n" + "=" * 78)
    print("Part 3 - what infeasibility does NOT mean")
    print("=" * 78)

    # A is stable, but no *diagonal* P can certify it.
    A = np.array([
        [-0.65, 0.52, -1.03],
        [-0.08, -1.31, -1.05],
        [0.26, -0.86, -0.38],
    ])
    eigs = np.linalg.eigvals(A)
    print("\nSystem matrix:")
    print(np.array2string(A, precision=2, suppress_small=True))
    print(f"  eigenvalues: {np.round(eigs, 4)}")
    print(f"  spectral abscissa {np.max(eigs.real):+.4f} -> stable")

    # Full P: feasible.
    problem, P = strict_lyapunov_lmi(A)
    problem.solve(solver=cp.CLARABEL)
    print(f"\n  full P:      status = {problem.status:20s} -> {classify(problem)}")
    Pv = _sym(P.value)
    print(f"    P =\n{np.array2string(Pv, precision=3, suppress_small=True)}")
    print(f"    min eig(P) = {np.min(np.linalg.eigvalsh(Pv)):.3f}")

    # Diagonal P: infeasible.
    n = A.shape[0]
    P_diag = cp.Variable((n, n), diag=True)
    restricted = cp.Problem(
        cp.Minimize(0),
        [P_diag >> np.eye(n), A.T @ P_diag + P_diag @ A << -EPS * np.eye(n)],
    )
    restricted.solve(solver=cp.CLARABEL)
    print(f"\n  diagonal P:  status = {restricted.status:20s} -> {classify(restricted)}")

    # Best margin over diagonal certificates (a scale-free diagnosis).
    t = cp.Variable()
    P_diag = cp.Variable((n, n), diag=True)
    margin_problem = cp.Problem(
        cp.Maximize(t),
        [P_diag >> np.eye(n), A.T @ P_diag + P_diag @ A << -t * np.eye(n)],
    )
    margin_problem.solve(solver=cp.CLARABEL)
    print(f"    best diagonal margin t* = {t.value:+.3f} "
          f"(< 0 means no diagonal P is even negative definite)")

    print("\n  The restricted LMI is infeasible, and that is a true statement:")
    print("  *no diagonal certificate exists*.  But the system itself is stable,")
    print("  as the eigenvalues and the full-P certificate show.  So an")
    print("  infeasibility result certifies 'no solution in the chosen class',")
    print("  not 'no stable system'.  The same caution applies to robust")
    print("  common-P problems: infeasibility only rules out a common quadratic")
    print("  Lyapunov function; it does not prove the family is unstable.")


def main():
    part1_primal()
    part2_certificate()
    part3_scope()


if __name__ == "__main__":
    main()
