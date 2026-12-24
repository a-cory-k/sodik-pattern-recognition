from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def compute_second_moment_torch(
    image: np.ndarray | torch.Tensor,
    derivative_sigma: float,
    integration_sigma: float,
    *,
    channel_metric: np.ndarray | torch.Tensor | None = None,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
    device: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute integrated second-moment data for gray or color images.

    Inputs may be grayscale ``HxW`` or color ``HxWxC`` arrays. Torch tensors may
    also be ``CxHxW``. The result is ``trace, D, qx, qy`` where:

    ``trace = A + C``
    ``D = sqrt((A - C)^2 + 4*B^2) = lambda_max - lambda_min``
    ``qx = (A - C) / D``
    ``qy = 2*B / D``

    For color images, ``channel_metric`` is the optional matrix ``G`` in
    ``A = Ix @ G @ Ix``.
    """
    x = _image_to_nchw_torch(image, torch, device)
    dx, dy = gaussian_derivatives_torch(
        x,
        derivative_sigma,
        truncate=truncate,
        normalize_derivatives=normalize_derivatives,
    )
    a, b, c = second_moment_components_torch(dx, dy, channel_metric)
    a = gaussian_smooth_torch(a[:, None], integration_sigma, truncate=truncate)[:, 0]
    b = gaussian_smooth_torch(b[:, None], integration_sigma, truncate=truncate)[:, 0]
    c = gaussian_smooth_torch(c[:, None], integration_sigma, truncate=truncate)[:, 0]
    trace, d, qx, qy = eigensystem_from_second_moment_torch(a, b, c)
    return trace[0], d[0], qx[0], qy[0]


def gaussian_derivatives_torch(
    image_nchw: Any,
    sigma: float,
    *,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[Any, Any]:
    """Return ``Dx, Dy`` from an ``NCHW`` tensor using derivative of Gaussian."""
    smooth, deriv = _gaussian_derivative_kernels_torch(
        sigma,
        image_nchw.device,
        image_nchw.dtype,
        truncate,
        normalize_derivatives,
    )
    channels = image_nchw.shape[1]
    radius = smooth.numel() // 2

    deriv_x = deriv.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    smooth_x = smooth.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    deriv_y = deriv.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    smooth_y = smooth.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)

    padded_x = F.pad(image_nchw, (radius, radius, 0, 0), mode="replicate")
    dx_h = F.conv2d(padded_x, deriv_x, groups=channels)
    sx_h = F.conv2d(padded_x, smooth_x, groups=channels)

    dx = F.conv2d(
        F.pad(dx_h, (0, 0, radius, radius), mode="replicate"),
        smooth_y,
        groups=channels,
    )
    dy = F.conv2d(
        F.pad(sx_h, (0, 0, radius, radius), mode="replicate"),
        deriv_y,
        groups=channels,
    )
    return dx, dy


def second_moment_components_torch(
    dx: Any,
    dy: Any,
    channel_metric: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Return ``A, B, C`` tensors from derivative tensors shaped ``NCHW``."""
    channels = dx.shape[1]

    if channel_metric is None:
        a = (dx * dx).sum(dim=1)
        b = (dx * dy).sum(dim=1)
        c = (dy * dy).sum(dim=1)
        return a, b, c

    metric = torch.as_tensor(
        channel_metric,
        dtype=dx.dtype,
        device=dx.device,
    )
    if tuple(metric.shape) != (channels, channels):
        raise ValueError("channel_metric must have shape CxC")

    a = torch.einsum("nchw,cd,ndhw->nhw", dx, metric, dx)
    b = torch.einsum("nchw,cd,ndhw->nhw", dx, metric, dy)
    c = torch.einsum("nchw,cd,ndhw->nhw", dy, metric, dy)
    return a, b, c


def gaussian_smooth_torch(
    image_nchw: Any,
    sigma: float,
    *,
    truncate: float = 3.0,
) -> Any:
    """Separable Gaussian smoothing for an ``NCHW`` tensor."""
    kernel = _gaussian_kernel_torch(
        sigma,
        image_nchw.device,
        image_nchw.dtype,
        truncate,
    )
    channels = image_nchw.shape[1]
    radius = kernel.numel() // 2
    kernel_x = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    kernel_y = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)

    tmp = F.conv2d(
        F.pad(image_nchw, (radius, radius, 0, 0), mode="replicate"),
        kernel_x,
        groups=channels,
    )
    return F.conv2d(
        F.pad(tmp, (0, 0, radius, radius), mode="replicate"),
        kernel_y,
        groups=channels,
    )


def eigensystem_from_second_moment_torch(
    a: Any,
    b: Any,
    c: Any,
    eps: float = 1e-20,
) -> tuple[Any, Any, Any, Any]:
    """Return ``trace, D, qx, qy`` from second-moment components."""
    u = a - c
    v = 2.0 * b
    d = torch.sqrt(u * u + v * v)
    trace = a + c
    qx = torch.where(d > eps, u / d, torch.zeros_like(d))
    qy = torch.where(d > eps, v / d, torch.zeros_like(d))
    return trace, d, qx, qy


def _image_to_nchw_torch(
    image: Any,
    torch_module: Any,
    device: str | None,
) -> Any:
    x = torch_module.as_tensor(image, dtype=torch_module.float32, device=device)
    if x.ndim == 2:
        return x[None, None]
    if x.ndim != 3:
        raise ValueError("image must be HxW grayscale, HxWxC color, or CxHxW")

    if x.shape[-1] in (1, 3):
        return x.permute(2, 0, 1)[None].contiguous()
    if x.shape[0] in (1, 3):
        return x[None].contiguous()
    raise ValueError("3D image must be HxWxC or CxHxW with C equal to 1 or 3")


def _gaussian_kernel_torch(
    sigma: float,
    device: Any,
    dtype: Any,
    truncate: float,
) -> Any:
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if truncate <= 0.0:
        raise ValueError("truncate must be positive")

    radius = max(1, int(np.ceil(float(truncate) * float(sigma))))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _gaussian_derivative_kernels_torch(
    sigma: float,
    device: Any,
    dtype: Any,
    truncate: float,
    normalize_derivatives: bool,
) -> tuple[Any, Any]:
    smooth = _gaussian_kernel_torch(sigma, device, dtype, truncate)
    radius = smooth.numel() // 2
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)

    derivative_scale = 1.0 / (sigma * sigma)
    if normalize_derivatives:
        derivative_scale *= sigma

    # Kernels are used as correlations; this sign is positive on increasing ramps.
    deriv = xs * derivative_scale * smooth
    return smooth, deriv
