"""Point-cloud transforms. Every function takes and returns a numpy array (N, 3).

Two groups:
  - TRAIN augmentation (paper Sec. 5.1): random rotation around the up axis + jitter
  - TEST-time stress tests for the ablation: permutation, SO(3) rotation, point dropout

Randomness: every function takes `rng`, a numpy Generator (np.random.default_rng(seed)).
Passing the generator explicitly makes runs reproducible.
"""
import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}


# ---------------------------------------------------------------------------
# Training augmentation
# ---------------------------------------------------------------------------
def rotation_matrix_up(angle, up_axis="z"):
    """3x3 rotation by `angle` (radians) around the up axis."""
    c, s = np.cos(angle), np.sin(angle)
    if up_axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    if up_axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    if up_axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    raise ValueError(f"unknown up_axis {up_axis}")


def rotate_up_axis(points, rng, up_axis="z"):
    """Spin the shape like on a turntable, by a random angle in [0, 2*pi)."""
    angle = rng.uniform(0, 2 * np.pi)
    R = rotation_matrix_up(angle, up_axis)
    return points @ R.T  # (N, 3) @ (3, 3) -> (N, 3); each row p becomes R p


def jitter(points, rng, sigma=0.01, clip=0.05):
    """Add small Gaussian noise to every coordinate, clipped to [-clip, clip]."""
    noise = np.clip(sigma * rng.standard_normal(points.shape), -clip, clip)
    return points + noise.astype(np.float32)


class TrainAugment:
    """Called by the dataset on every training sample: rotate, then jitter."""

    def __init__(self, up_axis="z", sigma=0.01, clip=0.05, seed=0):
        self.up_axis = up_axis
        self.sigma = sigma
        self.clip = clip
        self.rng = np.random.default_rng(seed)

    def __call__(self, points):
        points = rotate_up_axis(points, self.rng, self.up_axis)
        points = jitter(points, self.rng, self.sigma, self.clip)
        return points.astype(np.float32)


# ---------------------------------------------------------------------------
# Test-time stress tests (ablation)
# ---------------------------------------------------------------------------
def permute_points(points, rng):
    """Shuffle the ORDER of the points (the shape itself is unchanged)."""
    return points[rng.permutation(len(points))]


def random_so3_matrix(rng):
    """UNIFORM random 3D rotation (det = +1).

    Method: QR decomposition of a random Gaussian matrix, with a sign fix.
    (Random Euler angles are NOT uniform: they over-sample some orientations.)
    """
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))  # sign fix -> makes the distribution uniform
    if np.linalg.det(Q) < 0:     # det -1 would be a reflection (mirror), not a rotation
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def rotate_so3(points, rng):
    """Rotate in ANY direction: tilt, flip, upside down..."""
    R = random_so3_matrix(rng)
    return points @ R.T


def subsample(points, k, rng):
    """Keep a random subset of k points (e.g. 1024 -> 512 -> 256 -> 128)."""
    idx = rng.choice(len(points), size=k, replace=False)
    return points[idx]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pts = rng.standard_normal((1024, 3)).astype(np.float32)

    # rotations must keep distances to the center (only turn the shape)
    r = rotate_up_axis(pts, rng)
    print("up-rot keeps norms   :", np.allclose(np.linalg.norm(pts, axis=1), np.linalg.norm(r, axis=1), atol=1e-5))
    print("up-rot keeps z (up)  :", np.allclose(pts[:, 2], r[:, 2]))

    R = random_so3_matrix(rng)
    print("SO3 is orthogonal    :", np.allclose(R @ R.T, np.eye(3), atol=1e-5))
    print("SO3 det              :", round(float(np.linalg.det(R)), 5), "(expect 1.0)")

    j = jitter(pts, rng)
    print("jitter max change    :", float(np.abs(j - pts).max()), "(expect <= 0.05)")

    print("subsample shape      :", subsample(pts, 128, rng).shape, "(expect 128, 3)")
    p = permute_points(pts, rng)
    print("permute same set     :", np.allclose(np.sort(p, axis=0), np.sort(pts, axis=0)))

    aug = TrainAugment(seed=0)
    print("TrainAugment output  :", aug(pts).shape, aug(pts).dtype)
