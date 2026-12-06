import cvxpy as cp
import numpy as np

from infeasibility_demo_cvxpy import (
    classify,
    farkas_certificate,
    strict_lyapunov_lmi,
    verify_certificate,
)
from lti_stability_cvxpy import (
    lyapunov_certificate,
    robust_lyapunov_certificate,
    synthesize_state_feedback,
)


def test_continuous_stability():
    stable = lyapunov_certificate([[0.0, 1.0], [-2.0, -3.0]])
    assert stable["stable"]
    assert stable["margin"] > 0
    assert stable["P"] is not None
    assert np.min(np.linalg.eigvalsh(stable["P"])) > 0

    unstable = lyapunov_certificate([[0.0, 1.0], [3.0, -1.0]])
    assert not unstable["stable"]


def test_discrete_stability():
    stable = lyapunov_certificate([[0.9, 0.1], [0.0, 0.5]], discrete=True)
    unstable = lyapunov_certificate([[1.2, 0.0], [0.0, 0.5]], discrete=True)
    assert stable["stable"]
    assert not unstable["stable"]


def test_state_feedback_synthesis():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    result = synthesize_state_feedback(A, B)
    assert result is not None
    K, Q = result
    assert np.max(np.linalg.eigvals(A + B @ K).real) < 0
    assert np.min(np.linalg.eigvalsh(Q)) > 0


def test_robust_common_certificate():
    A0 = np.array([[-1.0, 0.0], [0.0, -2.0]])
    A1 = np.array([[0.0, 0.5], [0.5, 0.0]])
    ok, P = robust_lyapunov_certificate([A0 - A1, A0 + A1])
    assert ok
    assert P is not None
    assert np.min(np.linalg.eigvalsh(P)) > 0


def test_farkas_certificate_for_unstable_system():
    A = np.array([[0.0, 1.0], [3.0, -1.0]])

    primal, _ = strict_lyapunov_lmi(A)
    primal.solve(solver=cp.CLARABEL)
    assert classify(primal) == "infeasible"

    dual, W, _ = farkas_certificate(A)
    dual.solve(solver=cp.CLARABEL)
    assert classify(dual) == "feasible"

    checks = verify_certificate(A, W.value)
    assert checks["min_eig_W"] > -1e-7
    assert checks["min_eig_S"] > -1e-7
    assert abs(checks["normalization"] - 1.0) < 1e-6
    assert abs(checks["identity"] + 1.0) < 1e-6
