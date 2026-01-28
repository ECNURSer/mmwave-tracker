import numpy as np


def wrap_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def polar_to_cartesian(range_m, azimuth_rad, elevation_rad):
    """Convert polar radar coordinates to Cartesian."""
    r = range_m
    az = azimuth_rad
    el = elevation_rad
    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return x, y, z


def radial_velocity_to_cartesian(radial_velocity, azimuth_rad, elevation_rad):
    """Project radial velocity to Cartesian components along line-of-sight."""
    vr = radial_velocity
    az = azimuth_rad
    el = elevation_rad
    vx = vr * np.cos(el) * np.cos(az)
    vy = vr * np.cos(el) * np.sin(az)
    vz = vr * np.sin(el)
    return vx, vy, vz


def cartesian_to_polar(x, y, z, vx=None, vy=None, vz=None):
    """Convert Cartesian state (optionally with velocity) to polar measurement."""
    r = np.sqrt(x * x + y * y + z * z)
    az = np.arctan2(y, x)
    el = np.arctan2(z, np.sqrt(x * x + y * y))
    if vx is None or vy is None or vz is None:
        vr = 0.0
    else:
        denom = r if r > 1e-6 else 1e-6
        vr = (x * vx + y * vy + z * vz) / denom
    return r, az, el, vr
