from __future__ import annotations

from numba import boolean, float32, float64, int32, int64, types

F32_1D = float32[::1]
F32_2D = float32[:, ::1]
F64_1D = float64[::1]
F64_2D = float64[:, ::1]
F64_3D = float64[:, :, ::1]
I32_1D = int32[::1]
I32_2D = int32[:, ::1]
I64_1D = int64[::1]
I64_2D = int64[:, ::1]
U8_2D = types.uint8[:, ::1]
BOOL_1D = boolean[::1]
