"""Put a COLMAP model into the game's frame (metres east x, north y, up z) from the photos' GPS positions.

COLMAP's own model_aligner fits a full 3D similarity, which fails for street photos: they lie nearly on one
line, so the roll about that line is not fixed by the positions. Here "up" comes from the photos themselves
(street photos are taken upright: each camera's image-up direction, averaged), then scale, heading and position
are fitted on the ground plane, robustly (photos more than 3x the median misfit, or 8 m, are dropped and the fit
redone), and height from the median offset. The result is written as COLMAP's similarity file (scale, rotation
quaternion, translation), which its model_transformer applies.

Usage: python georef.py MODEL_TXT_DIR ref_positions.txt OUT_transform.txt
       python georef.py check MODEL_TXT_DIR ref_positions.txt     (after the transform)
(MODEL_TXT_DIR: the model converted to text with  colmap model_converter --output_type TXT)
Needs numpy (pip install numpy).
"""
import sys
from pathlib import Path

import numpy as np


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_images(txt_dir):
    cams = {}
    lines = [l for l in open(Path(txt_dir) / "images.txt") if not l.startswith("#")]
    for l in lines[::2]:
        p = l.split()
        R = quat_to_R(*map(float, p[1:5]))
        t = np.array(list(map(float, p[5:8])))
        cams[p[9]] = (-R.T @ t, R)
    return cams


def fit_2d(A, B):
    """Similarity B ~ s * Rz * A + t on 2D points (Umeyama)."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, mb - s * R @ ma


def main(txt_dir, ref_path, out_path):
    cams = read_images(txt_dir)
    ref = {}
    for l in open(ref_path):
        p = l.split()
        if len(p) >= 4:
            ref[p[0]] = np.array(list(map(float, p[1:4])))
    names = [n for n in cams if n in ref]
    if len(names) < 5:
        sys.exit(f"Only {len(names)} placed photos have GPS positions: too few to place the model.")
    C = np.array([cams[n][0] for n in names])
    G = np.array([ref[n] for n in names])
    # up: the image's up direction (camera -y) in the model, averaged over the photos
    up = np.mean([cams[n][1].T @ np.array([0.0, -1.0, 0.0]) for n in names], axis=0)
    up /= np.linalg.norm(up)
    # rotation taking up to +z
    v = np.cross(up, [0, 0, 1.0]); c = up @ [0, 0, 1.0]
    if np.linalg.norm(v) < 1e-9:
        R_up = np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_up = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    Cu = C @ R_up.T
    keep = np.ones(len(names), bool)
    for _ in range(3):
        s, R2, t2 = fit_2d(Cu[keep, :2], G[keep, :2])
        pred = (s * (R2 @ Cu[:, :2].T)).T + t2
        err = np.linalg.norm(pred - G[:, :2], axis=1)
        keep = err <= max(3 * np.median(err[keep]), 8.0) if keep.sum() > 8 else keep
    R3 = np.eye(3); R3[:2, :2] = R2
    R = s * R3 @ R_up
    z = (C @ R.T)[:, 2]
    tz = np.median(G[keep, 2] - z[keep])
    t = np.array([t2[0], t2[1], tz])
    # COLMAP's similarity file (Sim3d): "scale qw qx qy qz tx ty tz"
    Q = R / s
    w = np.sqrt(max(0.0, 1 + Q[0, 0] + Q[1, 1] + Q[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + Q[0, 0] - Q[1, 1] - Q[2, 2])) / 2, Q[2, 1] - Q[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - Q[0, 0] + Q[1, 1] - Q[2, 2])) / 2, Q[0, 2] - Q[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - Q[0, 0] - Q[1, 1] + Q[2, 2])) / 2, Q[1, 0] - Q[0, 1])
    Path(out_path).write_text(" ".join(f"{v:.9f}" for v in [s, w, x, y, z, *t]) + "\n")
    print(f"placed {keep.sum()} of {len(names)} photos; misfit on the ground median {np.median(err[keep]):.1f} m, "
          f"90% under {np.percentile(err[keep], 90):.1f} m; scale {s:.3f}")


def check(txt_dir, ref_path, limit=3.0):
    """After the transform: how far each placed photo is from its GPS position (stops the run if over limit)."""
    cams = read_images(txt_dir)
    ref = {l.split()[0]: np.array(list(map(float, l.split()[1:4]))) for l in open(ref_path) if len(l.split()) >= 4}
    e = np.array([np.linalg.norm(cams[n][0][:2] - ref[n][:2]) for n in cams if n in ref])
    print(f"check: {len(e)} photos, median {np.median(e):.2f} m from their GPS positions on the ground")
    if np.median(e) > limit:
        sys.exit(f"The model is not in place (median {np.median(e):.1f} m off): the transform file format may differ "
                 "in this COLMAP version. Send log.txt back.")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3])
    else:
        main(*sys.argv[1:4])
