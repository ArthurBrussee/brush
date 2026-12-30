# /// script
# requires-python = ">=3.12"
# dependencies = ["pycolmap==4.2.1", "numpy"]
# ///
"""Generate `camera_reference.json`: where COLMAP itself projects points, for
every camera model Brush loads. Run with `uv run generate_camera_reference.py`.

Per lens, rays fan out from the optical axis. `max_theta` is the angle (degrees)
at which a ray leaves the image or the distortion folds back, whichever comes
first: nothing beyond it is visible. COLMAP only projects the front hemisphere,
so rays still visible at its edge are left out. `points` are samples inside of that, as
[x, y, z, u, v]."""

import json
from pathlib import Path

import numpy as np
import pycolmap

SIZE = (960, 540)
CENTER = [470.0, 280.0]
MID = [480.0, 270.0]

LENSES = {
    "simple_pinhole": ("SIMPLE_PINHOLE", [500, *CENTER]),
    "pinhole": ("PINHOLE", [500, 480, *CENTER]),
    "simple_radial": ("SIMPLE_RADIAL", [700, *CENTER, -0.1]),
    "simple_radial_fold_past_corner": ("SIMPLE_RADIAL", [225, *MID, -0.01]),
    "simple_radial_fold_in_image": ("SIMPLE_RADIAL", [500, *MID, -0.2]),
    "radial": ("RADIAL", [500, *CENTER, 0.08, 0.02]),
    "radial_fold_in_image": ("RADIAL", [450, *CENTER, -0.3, 0.03]),
    "opencv": ("OPENCV", [450, 440, *CENTER, -0.25, 0.07, 0.002, -0.003]),
    "opencv_ultrawide": ("OPENCV", [200, 205, *MID, 0.001, 0, 0, 0]),
    "full_opencv": (
        "FULL_OPENCV",
        [450, 440, *CENTER, 0.3, 0.05, 0.002, -0.003, 0.01, 0.6, 0.1, 0.005],
    ),
    "full_opencv_fold_in_image": (
        "FULL_OPENCV",
        [430, 435, *MID, -0.28, 0.09, 0.001, -0.001, -0.013, 0, 0, 0],
    ),
    "simple_fisheye": ("SIMPLE_FISHEYE", [300, *CENTER]),
    "fisheye": ("FISHEYE", [300, 290, *CENTER]),
    "simple_radial_fisheye": ("SIMPLE_RADIAL_FISHEYE", [320, *CENTER, 0.02]),
    "radial_fisheye": ("RADIAL_FISHEYE", [320, *CENTER, 0.03, -0.01]),
    "opencv_fisheye": (
        "OPENCV_FISHEYE",
        [320, 315, *CENTER, 0.062, -0.00535, 0.00116, -0.00181],
    ),
    "opencv_fisheye_fold_in_image": (
        "OPENCV_FISHEYE",
        [330, 330, *MID, 0.05, -0.1, 0, 0],
    ),
    "thin_prism_fisheye": (
        "THIN_PRISM_FISHEYE",
        [300, 295, *CENTER, 0.04, -0.01, 0.0093, -0.003, 0.002, -0.0005, 0.0174, -0.0021],
    ),
}

THETAS = np.arange(0.0, 89.0, 0.05)
# Azimuths avoid the image axes and corners.
AZIMUTHS = np.radians(np.arange(10.0, 360.0, 45.0))


def lens(model: str, params: list[float]) -> dict:
    w, h = SIZE
    camera = pycolmap.Camera(model=model, width=w, height=h, params=params)
    center = np.array([camera.principal_point_x, camera.principal_point_y])
    focal = np.array([camera.mean_focal_length()] * 2)
    if len(camera.focal_length_idxs()) == 2:
        focal = np.array([camera.focal_length_x, camera.focal_length_y])

    rays, points = [], []
    for i, az in enumerate(AZIMUTHS):
        t = np.radians(THETAS)
        # Vary the depth: projections must not depend on it.
        dirs = np.stack([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), np.cos(t)], 1)
        xyz = dirs * (1.0 + i)
        uv = camera.img_from_cam(xyz)
        radius = np.linalg.norm((uv - center) / focal, axis=1)
        inside = np.all((uv >= 0) & (uv <= [w, h]), axis=1)
        rising = np.append(True, np.diff(radius) > 0)
        ok = np.isfinite(radius) & inside & rising
        end = len(ok) if ok.all() else int(np.argmin(ok))
        if end < len(ok):
            rays.append([round(float(np.degrees(az)), 3), round(float(THETAS[end - 1]), 3)])
        for j in np.linspace(0, end - 1, 8)[:-1].astype(int):
            p = np.round(xyz[j], 6)
            points.append([*p.tolist(), *np.round(camera.img_from_cam(p[None])[0], 4).tolist()])
    return {
        "camera": " ".join(map(str, [model, w, h, *map(float, params)])),
        "focal": focal.tolist(),
        "rays": rays,
        "points": points,
    }


out = {name: lens(*spec) for name, spec in LENSES.items()}
body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in out.items())
path = Path(__file__).parent / "camera_reference.json"
path.write_text("{\n" + body + "\n}\n", newline="\n")
for name, v in out.items():
    print(name, "max theta", min(r[1] for r in v["rays"]), max(r[1] for r in v["rays"]))
