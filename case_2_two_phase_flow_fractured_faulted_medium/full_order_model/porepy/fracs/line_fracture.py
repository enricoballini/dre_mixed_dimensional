import numpy as np

from .fracture import Fracture


class LineFracture(Fracture):
    def sort_points(self) -> np.ndarray:
        return np.arange(2)


    def compute_centroid(self) -> np.ndarray:
        return np.mean(self.pts, axis=1)

    def compute_normal(self) -> np.ndarray:
        diff = np.diff(self.pts, axis=1)
        normal = np.array([diff[0], -diff[1]])
        return normal / np.linalg.norm(normal)

    def _check_pts(self):
        if self.pts.shape != (2, 2):
            raise ValueError(
                "pts defining a LineFracture should have dimensions 2 x 2."
            )
        if np.all(np.isclose(self.pts[:, 0], self.pts[:, 1])):
            raise ValueError("Need two distinct pts to define a LineFracture.")

    def length(self):
        diff = np.diff(self.pts, axis=1)
        return np.linalg.norm(diff)
