"""US Standard Atmosphere 1976 (geopotential layers up to 86 km)."""
import math

_G0, _R, _M = 9.80665, 8.31446, 0.0289644
_LAYERS = [  # base geopotential altitude [m], base T [K], lapse [K/m]
    (0.0, 288.15, -0.0065),
    (11000.0, 216.65, 0.0),
    (20000.0, 216.65, 0.001),
    (32000.0, 228.65, 0.0028),
    (47000.0, 270.65, 0.0),
    (51000.0, 270.65, -0.0028),
    (71000.0, 214.65, -0.002),
    (84852.0, 186.946, 0.0),
]


def atmosphere(alt_m: float):
    """Return (pressure [Pa], temperature [K]) at geometric altitude ``alt_m``."""
    h = 6356766.0 * alt_m / (6356766.0 + alt_m)  # geopotential altitude
    p = 101325.0
    for i, (hb, Tb, L) in enumerate(_LAYERS):
        h_top = _LAYERS[i + 1][0] if i + 1 < len(_LAYERS) else float("inf")
        dh = min(h, h_top) - hb
        if L == 0.0:
            p_top = p * math.exp(-_G0 * _M * dh / (_R * Tb))
        else:
            p_top = p * ((Tb + L * dh) / Tb) ** (-_G0 * _M / (_R * L))
        if h <= h_top:
            return p_top, Tb + L * dh
        p = p_top
    raise AssertionError("unreachable")
