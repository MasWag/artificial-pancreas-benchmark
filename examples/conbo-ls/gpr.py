"""Gaussian-process surrogates for ConBO-LS.

ConBO takes its GP as a plug-in object with ``fit_gpr(X, Y)`` and ``predict_gpr(X) -> (mean, std)``.
Three backends are available:

``archcomp-cpu`` (default)
    :class:`ArchCompCPUGPR`, an independently written CPU equivalent of the surrogate used by
    ConBO at ARCH-COMP 2024 (``ExternalGPR`` in ``ConBOExp/benchmarks/gpr_external.py`` of the
    ARCH-COMP repeatability package): an exact GP with zero mean, a Matern-5/2 kernel (length scale
    initialized to 1, no output scale), a Gaussian likelihood, standardized inputs and unscaled
    outputs, whose hyperparameters are fitted with botorch's ``fit_gpytorch_model``. The test
    suite checks that it reproduces the upstream class on the same data.
``archcomp``
    The upstream ``ExternalGPR`` itself, imported unmodified from the ARCH-COMP git submodule. It
    places its tensors on CUDA unconditionally and therefore needs a GPU.
``internal``
    ConBO's own ``lsemibo.gprInterface.InternalGPR`` (scikit-learn), unmodified.

:class:`DeadlineGPR` wraps any backend and checks the campaign deadline around every fit and
prediction. ConBO predicts at every acquisition-function evaluation, so the timeout is checked
frequently during an optimization step; a single fit or prediction is not interrupted.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

#: ARCH-COMP 2024 repeatability package (git submodule ``examples/conbo-ls/ARCH-Comp-2024-Repeatability``).
ARCHCOMP_REVISION = "cpslab-asu/ARCH-Comp-2024-Repeatability@537de5951c6a2eabb6f4aca9739a7b0a15b95824"
ARCHCOMP_BENCHMARKS = Path(__file__).resolve().parent / "ARCH-Comp-2024-Repeatability" / "ConBOExp" / "benchmarks"

BACKENDS = ("archcomp-cpu", "archcomp", "internal")


def _check_archcomp_submodule() -> None:
    if not (ARCHCOMP_BENCHMARKS / "gpr_external.py").exists():
        raise FileNotFoundError(
            f"{ARCHCOMP_BENCHMARKS / 'gpr_external.py'} not found; run `git submodule update --init`"
        )


def load_archcomp_module():
    """Import the upstream ``gpr_external`` module from the ARCH-COMP submodule."""
    _check_archcomp_submodule()
    if str(ARCHCOMP_BENCHMARKS) not in sys.path:
        sys.path.append(str(ARCHCOMP_BENCHMARKS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import gpr_external

    return gpr_external


class ArchCompCPUGPR:
    """CPU equivalent of ARCH-COMP 2024's ``ExternalGPR`` (see the module docstring)."""

    def __init__(self):
        from gpytorch.kernels import MaternKernel

        self.scale = StandardScaler()
        # As upstream, the kernel is created once with length scale 1. ConBO deep-copies the
        # surrogate before every fit, so each fit starts from this initial kernel.
        self.kernel = MaternKernel()
        self.kernel.lengthscale = 1

    def fit_gpr(self, X, Y):
        import gpytorch
        import torch
        from botorch import fit_gpytorch_model

        x = torch.from_numpy(self.scale.fit_transform(X))
        y = torch.from_numpy(np.asarray(Y))
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = _ExactGP(x, y, self.likelihood, self.kernel)
        self.model.train()
        self.likelihood.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fit_gpytorch_model(mll)

    def predict_gpr(self, X):
        import gpytorch
        import torch

        x = torch.from_numpy(self.scale.transform(X))
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = self.likelihood(self.model(x))
            return predictions.mean.numpy(), predictions.stddev.numpy()


def _ExactGP(x, y, likelihood, kernel):
    import gpytorch

    class ExactGP(gpytorch.models.ExactGP):
        def __init__(self):
            super().__init__(x, y, likelihood)
            self.mean_module = gpytorch.means.ZeroMean()
            self.covar_module = kernel

        def forward(self, z):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(z), self.covar_module(z))

    return ExactGP()


class DeadlineGPR:
    """Checks ``deadline`` (an ``adapter.Deadline``) before and after every fit and prediction."""

    def __init__(self, inner, deadline):
        self.inner = inner
        self.deadline = deadline

    def fit_gpr(self, X, Y):
        self.deadline.check()
        self.inner.fit_gpr(X, Y)
        self.deadline.check()

    def predict_gpr(self, X):
        self.deadline.check()
        prediction = self.inner.predict_gpr(X)
        self.deadline.check()
        return prediction


def check_backend(backend: str) -> None:
    """Raise if ``backend`` is unknown or cannot run here (``archcomp``: no CUDA or no submodule)."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown GP backend {backend!r}; choose from {BACKENDS}")
    if backend == "archcomp":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("--gpr archcomp runs ARCH-COMP's ExternalGPR, which requires CUDA; use archcomp-cpu")
        _check_archcomp_submodule()


def make_gpr(backend: str, deadline):
    """The surrogate ``backend`` (one of :data:`BACKENDS`) wrapped in :class:`DeadlineGPR`."""
    check_backend(backend)
    if backend == "archcomp-cpu":
        inner = ArchCompCPUGPR()
    elif backend == "archcomp":
        inner = load_archcomp_module().ExternalGPR()
    else:  # internal
        from lsemibo.gprInterface import InternalGPR

        inner = InternalGPR()
    return DeadlineGPR(inner, deadline)
