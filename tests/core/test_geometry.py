import torch
from torch.autograd import gradcheck

from sonar_rendering.core.geometry import _safe_norm


def test_safe_norm_basic():
    """_safe_norm should return the Euclidean norm for a simple vector."""
    v = torch.tensor([[3.0, 4.0, 0.0]])
    out = _safe_norm(v)
    assert out.shape == (1, 1)
    assert torch.allclose(out, torch.tensor([[5.0]]))


def test_safe_norm_zero():
    """Norm of the zero vector should fall back to the eps value."""
    v = torch.zeros(2, 3)
    out = _safe_norm(v, eps=1e-6)
    assert torch.allclose(out, torch.full((2, 1), 1e-3))


def test_safe_norm_grad():
    """Ensure _safe_norm has a valid autograd gradient."""
    v = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    assert gradcheck(_safe_norm, (v,))
