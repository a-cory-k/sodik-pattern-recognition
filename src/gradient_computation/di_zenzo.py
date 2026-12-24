from __future__ import annotations

import numpy as np
from numba import njit, prange


def di_zenzo_gray_gradient(
    image: np.ndarray,
    sigma: float = 1.0,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return grayscale Di Zenzo magnitude and normalized direction.

    Spatial derivatives are computed with a first derivative of Gaussian. The
    kernel radius is ``ceil(truncate * sigma)`` and borders are replicated.
    When ``normalize_derivatives`` is true, first derivatives are multiplied by
    ``sigma`` for scale-normalized derivative responses.

    For a grayscale image, this returns ``dx**2 + dy**2`` as magnitude and the
    normalized double-angle direction:
    ``qx=(dx**2-dy**2)/(dx**2+dy**2)``, ``qy=2*dx*dy/(dx**2+dy**2)``.
    """
    arr = np.ascontiguousarray(image, dtype=np.float32)

    if arr.ndim != 2:
        raise ValueError("gray image must be HxW")

    smooth, deriv = _gaussian_derivative_kernels(
        sigma,
        truncate,
        normalize_derivatives,
    )
    dx, dy = _gaussian_derivatives_gray(arr, smooth, deriv)
    return di_zenzo_gray_from_derivatives(dx, dy)


def di_zenzo_color_gradient(
    image: np.ndarray,
    sigma: float = 1.0,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return color Di Zenzo magnitude and normalized principal direction.

    Spatial derivatives are computed with a first derivative of Gaussian. The
    kernel radius is ``ceil(truncate * sigma)`` and borders are replicated.
    When ``normalize_derivatives`` is true, first derivatives are multiplied by
    ``sigma`` for scale-normalized derivative responses. Channels are combined
    through the Di Zenzo structure tensor.
    """
    arr = np.ascontiguousarray(image, dtype=np.float32)

    if arr.ndim != 3:
        raise ValueError("color image must be HxWxC")

    smooth, deriv = _gaussian_derivative_kernels(
        sigma,
        truncate,
        normalize_derivatives,
    )
    dx, dy = _gaussian_derivatives_color(arr, smooth, deriv)
    return di_zenzo_color_from_derivatives(dx, dy)


def di_zenzo_color_gradient_with_metric(
    image: np.ndarray,
    metric: np.ndarray,
    sigma: float = 1.0,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return color Di Zenzo components using a channel metric matrix.

    The structure tensor entries are computed as ``Ix @ metric @ Ix``,
    ``Ix @ metric @ Iy``, and ``Iy @ metric @ Iy`` for each pixel.
    """
    arr = np.ascontiguousarray(image, dtype=np.float32)
    metric_arr = np.ascontiguousarray(metric, dtype=np.float32)

    if arr.ndim != 3:
        raise ValueError("color image must be HxWxC")
    if metric_arr.shape != (arr.shape[2], arr.shape[2]):
        raise ValueError("metric must have shape CxC for image channel count C")

    smooth, deriv = _gaussian_derivative_kernels(
        sigma,
        truncate,
        normalize_derivatives,
    )
    dx, dy = _gaussian_derivatives_color(arr, smooth, deriv)
    return di_zenzo_color_from_derivatives_with_metric(dx, dy, metric_arr)


def di_zenzo_color_gradient_with_metric_eigenvalues(
    image: np.ndarray,
    metric: np.ndarray,
    sigma: float = 1.0,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return lambda max, lambda min, qx, qy using a channel metric matrix."""
    arr = np.ascontiguousarray(image, dtype=np.float32)
    metric_arr = np.ascontiguousarray(metric, dtype=np.float32)

    if arr.ndim != 3:
        raise ValueError("color image must be HxWxC")
    if metric_arr.shape != (arr.shape[2], arr.shape[2]):
        raise ValueError("metric must have shape CxC for image channel count C")

    smooth, deriv = _gaussian_derivative_kernels(
        sigma,
        truncate,
        normalize_derivatives,
    )
    dx, dy = _gaussian_derivatives_color(arr, smooth, deriv)
    return di_zenzo_color_from_derivatives_with_metric_eigenvalues(
        dx,
        dy,
        metric_arr,
    )


def di_zenzo_color_integrated_gradient_with_metric_eigenvalues(
    image: np.ndarray,
    metric: np.ndarray,
    sigma: float = 1.0,
    rho: float = 2.0,
    truncate: float = 3.0,
    normalize_derivatives: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return integrated color Di Zenzo tensor eigenvalues and direction.

    ``sigma`` controls the Gaussian derivative scale. ``rho`` controls the
    integration scale used to smooth the tensor components ``A/B/C`` before
    eigendecomposition.
    """
    arr = np.ascontiguousarray(image, dtype=np.float32)
    metric_arr = np.ascontiguousarray(metric, dtype=np.float32)

    if arr.ndim != 3:
        raise ValueError("color image must be HxWxC")
    if metric_arr.shape != (arr.shape[2], arr.shape[2]):
        raise ValueError("metric must have shape CxC for image channel count C")
    if rho <= 0.0:
        raise ValueError("rho must be positive")

    smooth, deriv = _gaussian_derivative_kernels(
        sigma,
        truncate,
        normalize_derivatives,
    )
    dx, dy = _gaussian_derivatives_color(arr, smooth, deriv)
    a, b, c = _color_metric_tensor_components(dx, dy, metric_arr)

    integration_kernel = _gaussian_smoothing_kernel(rho, truncate)
    a = _gaussian_smooth_gray(a, integration_kernel)
    b = _gaussian_smooth_gray(b, integration_kernel)
    c = _gaussian_smooth_gray(c, integration_kernel)

    return _di_zenzo_from_tensor_components(a, b, c)


def di_zenzo_gray_from_derivatives(
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return grayscale Di Zenzo magnitude, qx, qy from HxW derivatives."""
    dx_arr = np.ascontiguousarray(dx, dtype=np.float32)
    dy_arr = np.ascontiguousarray(dy, dtype=np.float32)

    if dx_arr.shape != dy_arr.shape:
        raise ValueError("dx and dy must have the same shape")
    if dx_arr.ndim != 2:
        raise ValueError("gray dx and dy must be HxW arrays")

    return _di_zenzo_from_derivatives_gray(dx_arr, dy_arr)


def di_zenzo_color_from_derivatives(
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return color Di Zenzo magnitude, qx, qy from HxWxC derivatives."""
    dx_arr = np.ascontiguousarray(dx, dtype=np.float32)
    dy_arr = np.ascontiguousarray(dy, dtype=np.float32)

    if dx_arr.shape != dy_arr.shape:
        raise ValueError("dx and dy must have the same shape")
    if dx_arr.ndim != 3:
        raise ValueError("color dx and dy must be HxWxC arrays")

    return _di_zenzo_from_derivatives_color(dx_arr, dy_arr)


def di_zenzo_color_from_derivatives_with_metric(
    dx: np.ndarray,
    dy: np.ndarray,
    metric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return color Di Zenzo components from HxWxC derivatives and CxC metric."""
    dx_arr = np.ascontiguousarray(dx, dtype=np.float32)
    dy_arr = np.ascontiguousarray(dy, dtype=np.float32)
    metric_arr = np.ascontiguousarray(metric, dtype=np.float32)

    if dx_arr.shape != dy_arr.shape:
        raise ValueError("dx and dy must have the same shape")
    if dx_arr.ndim != 3:
        raise ValueError("color dx and dy must be HxWxC arrays")
    if metric_arr.shape != (dx_arr.shape[2], dx_arr.shape[2]):
        raise ValueError("metric must have shape CxC for derivative channel count C")

    return _di_zenzo_from_derivatives_color_metric(dx_arr, dy_arr, metric_arr)


def di_zenzo_color_from_derivatives_with_metric_eigenvalues(
    dx: np.ndarray,
    dy: np.ndarray,
    metric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return lambda max, lambda min, qx, qy from derivatives and CxC metric."""
    dx_arr = np.ascontiguousarray(dx, dtype=np.float32)
    dy_arr = np.ascontiguousarray(dy, dtype=np.float32)
    metric_arr = np.ascontiguousarray(metric, dtype=np.float32)

    if dx_arr.shape != dy_arr.shape:
        raise ValueError("dx and dy must have the same shape")
    if dx_arr.ndim != 3:
        raise ValueError("color dx and dy must be HxWxC arrays")
    if metric_arr.shape != (dx_arr.shape[2], dx_arr.shape[2]):
        raise ValueError("metric must have shape CxC for derivative channel count C")

    return _di_zenzo_from_derivatives_color_metric_eigenvalues(
        dx_arr,
        dy_arr,
        metric_arr,
    )


def _gaussian_derivative_kernels(
    sigma: float,
    truncate: float,
    normalize_derivatives: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if truncate <= 0.0:
        raise ValueError("truncate must be positive")

    radius = max(1, int(np.ceil(float(truncate) * float(sigma))))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)

    smooth = np.exp(-(xs * xs) / np.float32(2.0 * sigma * sigma))
    smooth /= np.sum(smooth)

    derivative_scale = np.float32(1.0 / (sigma * sigma))
    if normalize_derivatives:
        derivative_scale *= np.float32(sigma)

    # The kernels below are used as correlations, so the derivative sign is
    # chosen to give a positive response for an increasing left-to-right ramp.
    deriv = xs * derivative_scale * smooth
    return (
        np.ascontiguousarray(smooth, dtype=np.float32),
        np.ascontiguousarray(deriv, dtype=np.float32),
    )


def _gaussian_smoothing_kernel(
    sigma: float,
    truncate: float,
) -> np.ndarray:
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if truncate <= 0.0:
        raise ValueError("truncate must be positive")

    radius = max(1, int(np.ceil(float(truncate) * float(sigma))))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    smooth = np.exp(-(xs * xs) / np.float32(2.0 * sigma * sigma))
    smooth /= np.sum(smooth)
    return np.ascontiguousarray(smooth, dtype=np.float32)


@njit(cache=True, fastmath=True, parallel=True)
def _gaussian_derivatives_gray(
    image: np.ndarray,
    smooth: np.ndarray,
    deriv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape
    radius = smooth.size // 2

    dx_h = np.empty((h, w), dtype=np.float32)
    sx_h = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            acc_dx = 0.0
            acc_sx = 0.0
            for k in range(smooth.size):
                xx = x + k - radius
                if xx < 0:
                    xx = 0
                elif xx >= w:
                    xx = w - 1

                value = float(image[y, xx])
                acc_dx += float(deriv[k]) * value
                acc_sx += float(smooth[k]) * value

            dx_h[y, x] = acc_dx
            sx_h[y, x] = acc_sx

    dx = np.empty((h, w), dtype=np.float32)
    dy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            acc_dx = 0.0
            acc_dy = 0.0
            for k in range(smooth.size):
                yy = y + k - radius
                if yy < 0:
                    yy = 0
                elif yy >= h:
                    yy = h - 1

                acc_dx += float(smooth[k]) * float(dx_h[yy, x])
                acc_dy += float(deriv[k]) * float(sx_h[yy, x])

            dx[y, x] = acc_dx
            dy[y, x] = acc_dy

    return dx, dy


@njit(cache=True, fastmath=True, parallel=True)
def _gaussian_smooth_gray(
    image: np.ndarray,
    kernel: np.ndarray,
) -> np.ndarray:
    h, w = image.shape
    radius = kernel.size // 2
    tmp = np.empty((h, w), dtype=np.float32)
    out = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            acc = 0.0
            for k in range(kernel.size):
                xx = x + k - radius
                if xx < 0:
                    xx = 0
                elif xx >= w:
                    xx = w - 1
                acc += float(kernel[k]) * float(image[y, xx])
            tmp[y, x] = acc

    for y in prange(h):
        for x in range(w):
            acc = 0.0
            for k in range(kernel.size):
                yy = y + k - radius
                if yy < 0:
                    yy = 0
                elif yy >= h:
                    yy = h - 1
                acc += float(kernel[k]) * float(tmp[yy, x])
            out[y, x] = acc

    return out


@njit(cache=True, fastmath=True, parallel=True)
def _gaussian_derivatives_color(
    image: np.ndarray,
    smooth: np.ndarray,
    deriv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h, w, channels = image.shape
    radius = smooth.size // 2

    dx_h = np.empty((h, w, channels), dtype=np.float32)
    sx_h = np.empty((h, w, channels), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            for ch in range(channels):
                acc_dx = 0.0
                acc_sx = 0.0
                for k in range(smooth.size):
                    xx = x + k - radius
                    if xx < 0:
                        xx = 0
                    elif xx >= w:
                        xx = w - 1

                    value = float(image[y, xx, ch])
                    acc_dx += float(deriv[k]) * value
                    acc_sx += float(smooth[k]) * value

                dx_h[y, x, ch] = acc_dx
                sx_h[y, x, ch] = acc_sx

    dx = np.empty((h, w, channels), dtype=np.float32)
    dy = np.empty((h, w, channels), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            for ch in range(channels):
                acc_dx = 0.0
                acc_dy = 0.0
                for k in range(smooth.size):
                    yy = y + k - radius
                    if yy < 0:
                        yy = 0
                    elif yy >= h:
                        yy = h - 1

                    acc_dx += float(smooth[k]) * float(dx_h[yy, x, ch])
                    acc_dy += float(deriv[k]) * float(sx_h[yy, x, ch])

                dx[y, x, ch] = acc_dx
                dy[y, x, ch] = acc_dy

    return dx, dy


@njit(cache=True, fastmath=True, parallel=True)
def _di_zenzo_from_derivatives_gray(
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = dx.shape
    magnitude = np.empty((h, w), dtype=np.float32)
    qx = np.empty((h, w), dtype=np.float32)
    qy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            gx = float(dx[y, x])
            gy = float(dy[y, x])
            a = gx * gx
            b = gx * gy
            c = gy * gy

            d = np.sqrt((a - c) * (a - c) + 4.0 * b * b)
            magnitude[y, x] = 0.5 * (a + c + d)

            if d <= 1e-20:
                qx[y, x] = 0.0
                qy[y, x] = 0.0
            else:
                qx[y, x] = (a - c) / d
                qy[y, x] = (2.0 * b) / d

    return magnitude, qx, qy


@njit(cache=True, fastmath=True, parallel=True)
def _di_zenzo_from_derivatives_color(
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w, channels = dx.shape
    magnitude = np.empty((h, w), dtype=np.float32)
    qx = np.empty((h, w), dtype=np.float32)
    qy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            a = 0.0
            b = 0.0
            c = 0.0

            for ch in range(channels):
                gx = float(dx[y, x, ch])
                gy = float(dy[y, x, ch])
                a += gx * gx
                b += gx * gy
                c += gy * gy

            d = np.sqrt((a - c) * (a - c) + 4.0 * b * b)
            magnitude[y, x] = 0.5 * (a + c + d)

            if d <= 1e-20:
                qx[y, x] = 0.0
                qy[y, x] = 0.0
            else:
                qx[y, x] = (a - c) / d
                qy[y, x] = (2.0 * b) / d

    return magnitude, qx, qy


@njit(cache=True, fastmath=True, parallel=True)
def _di_zenzo_from_derivatives_color_metric(
    dx: np.ndarray,
    dy: np.ndarray,
    metric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w, channels = dx.shape
    magnitude = np.empty((h, w), dtype=np.float32)
    qx = np.empty((h, w), dtype=np.float32)
    qy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            a = 0.0
            b = 0.0
            c = 0.0

            for i in range(channels):
                ix_i = float(dx[y, x, i])
                iy_i = float(dy[y, x, i])

                for j in range(channels):
                    g = float(metric[i, j])
                    ix_j = float(dx[y, x, j])
                    iy_j = float(dy[y, x, j])

                    a += ix_i * g * ix_j
                    b += ix_i * g * iy_j
                    c += iy_i * g * iy_j

            d = np.sqrt((a - c) * (a - c) + 4.0 * b * b)
            magnitude[y, x] = 0.5 * (a + c + d)

            if d <= 1e-20:
                qx[y, x] = 0.0
                qy[y, x] = 0.0
            else:
                qx[y, x] = (a - c) / d
                qy[y, x] = (2.0 * b) / d

    return magnitude, qx, qy


@njit(cache=True, fastmath=True, parallel=True)
def _di_zenzo_from_derivatives_color_metric_eigenvalues(
    dx: np.ndarray,
    dy: np.ndarray,
    metric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w, channels = dx.shape
    lambda_max = np.empty((h, w), dtype=np.float32)
    lambda_min = np.empty((h, w), dtype=np.float32)
    qx = np.empty((h, w), dtype=np.float32)
    qy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            a = 0.0
            b = 0.0
            c = 0.0

            for i in range(channels):
                ix_i = float(dx[y, x, i])
                iy_i = float(dy[y, x, i])

                for j in range(channels):
                    g = float(metric[i, j])
                    ix_j = float(dx[y, x, j])
                    iy_j = float(dy[y, x, j])

                    a += ix_i * g * ix_j
                    b += ix_i * g * iy_j
                    c += iy_i * g * iy_j

            d = np.sqrt((a - c) * (a - c) + 4.0 * b * b)
            trace = a + c
            lambda_max[y, x] = 0.5 * (trace + d)
            lambda_min[y, x] = 0.5 * (trace - d)

            if d <= 1e-20:
                qx[y, x] = 0.0
                qy[y, x] = 0.0
            else:
                qx[y, x] = (a - c) / d
                qy[y, x] = (2.0 * b) / d

    return lambda_max, lambda_min, qx, qy


@njit(cache=True, fastmath=True, parallel=True)
def _color_metric_tensor_components(
    dx: np.ndarray,
    dy: np.ndarray,
    metric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w, channels = dx.shape
    a_arr = np.empty((h, w), dtype=np.float32)
    b_arr = np.empty((h, w), dtype=np.float32)
    c_arr = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            a = 0.0
            b = 0.0
            c = 0.0

            for i in range(channels):
                ix_i = float(dx[y, x, i])
                iy_i = float(dy[y, x, i])

                for j in range(channels):
                    g = float(metric[i, j])
                    ix_j = float(dx[y, x, j])
                    iy_j = float(dy[y, x, j])

                    a += ix_i * g * ix_j
                    b += ix_i * g * iy_j
                    c += iy_i * g * iy_j

            a_arr[y, x] = a
            b_arr[y, x] = b
            c_arr[y, x] = c

    return a_arr, b_arr, c_arr


@njit(cache=True, fastmath=True, parallel=True)
def _di_zenzo_from_tensor_components(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    c_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = a_arr.shape
    lambda_max = np.empty((h, w), dtype=np.float32)
    lambda_min = np.empty((h, w), dtype=np.float32)
    qx = np.empty((h, w), dtype=np.float32)
    qy = np.empty((h, w), dtype=np.float32)

    for y in prange(h):
        for x in range(w):
            a = float(a_arr[y, x])
            b = float(b_arr[y, x])
            c = float(c_arr[y, x])

            d = np.sqrt((a - c) * (a - c) + 4.0 * b * b)
            trace = a + c
            lambda_max[y, x] = 0.5 * (trace + d)
            lambda_min[y, x] = 0.5 * (trace - d)

            if d <= 1e-20:
                qx[y, x] = 0.0
                qy[y, x] = 0.0
            else:
                qx[y, x] = (a - c) / d
                qy[y, x] = (2.0 * b) / d

    return lambda_max, lambda_min, qx, qy
