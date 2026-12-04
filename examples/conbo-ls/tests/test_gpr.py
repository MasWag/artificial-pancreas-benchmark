"""GP surrogates: the CPU backend reproduces ARCH-COMP's ExternalGPR; deadlines interrupt GP calls."""

from __future__ import annotations

import copy
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lsemibo")
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapter import TIMEOUT, CampaignStop, Deadline  # noqa: E402
from gpr import ArchCompCPUGPR, DeadlineGPR, load_archcomp_module, make_gpr  # noqa: E402


@contextmanager
def cuda_as_cpu():
    """Test-only: make ``.cuda()`` a no-op so that the upstream class can run on a CPU."""
    saved = torch.Tensor.cuda, torch.nn.Module.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    try:
        yield
    finally:
        torch.Tensor.cuda, torch.nn.Module.cuda = saved


@pytest.mark.parametrize("n", [20, 200])
def test_cpu_backend_reproduces_upstream_external_gpr(n):
    rng = np.random.default_rng(n)
    x, xt = rng.random((n, 24)), rng.random((50, 24))
    y = np.sin(3 * x[:, 0]) + x.sum(axis=1)
    with cuda_as_cpu():
        upstream = load_archcomp_module().ExternalGPR()
        # ConBO deep-copies the surrogate before every fit; do the same for both
        upstream = copy.deepcopy(upstream)
        upstream.fit_gpr(x, y)
        mu_up, sd_up = upstream.predict_gpr(xt)
    ours = copy.deepcopy(ArchCompCPUGPR())
    ours.fit_gpr(x, y)
    mu, sd = ours.predict_gpr(xt)
    assert mu.shape == sd.shape == (50,)
    np.testing.assert_array_equal(mu, mu_up)
    np.testing.assert_array_equal(sd, sd_up)


def test_deadline_interrupts_fit_and_predict():
    class Counting:
        fits = predicts = 0

        def fit_gpr(self, x, y):
            Counting.fits += 1

        def predict_gpr(self, x):
            Counting.predicts += 1
            return np.zeros(len(x)), np.ones(len(x))

    now = [0.0]
    gp = DeadlineGPR(Counting(), Deadline(10.0, lambda: now[0]))
    gp.fit_gpr(np.zeros((2, 1)), np.zeros(2))
    gp.predict_gpr(np.zeros((2, 1)))
    now[0] = 10.0
    for call in (lambda: gp.fit_gpr(np.zeros((2, 1)), np.zeros(2)), lambda: gp.predict_gpr(np.zeros((2, 1)))):
        with pytest.raises(CampaignStop) as stop:
            call()
        assert stop.value.status == TIMEOUT
    assert Counting.fits == 1 and Counting.predicts == 1


def test_internal_backend_is_upstream_conbo():
    from lsemibo.gprInterface import InternalGPR

    assert isinstance(make_gpr("internal", Deadline(None)).inner, InternalGPR)


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_archcomp_backend_requires_cuda():
    with pytest.raises(RuntimeError, match="CUDA"):
        make_gpr("archcomp", Deadline(None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_archcomp_backend_on_gpu():  # pragma: no cover - GPU only
    rng = np.random.default_rng(0)
    x = rng.random((30, 24))
    gp = make_gpr("archcomp", Deadline(None))
    gp.fit_gpr(x, x.sum(axis=1))
    mu, sd = gp.predict_gpr(x[:5])
    assert mu.shape == sd.shape == (5,) and np.all(np.isfinite(mu))
