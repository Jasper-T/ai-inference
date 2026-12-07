import cv2
import numpy as np

from ai_inference.processing.ops.image import image_list

TARGET_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def alignment_matrix(keypoints):
    """Validate five landmarks and return the similarity transform without warping."""
    source = np.asarray(keypoints, dtype=np.float64)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError("SFace requires five finite xy landmarks in YuNet order")
    x = source - source.mean(0)
    y = TARGET_POINTS - TARGET_POINTS.mean(0)
    variance = np.sum(x * x) / 5
    if variance < 1e-6 or np.linalg.matrix_rank(x) < 2:
        raise ValueError("degenerate face landmarks")
    u, s, vt = np.linalg.svd(y.T @ x / 5)
    sign = np.array([1.0, 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0])
    rotation = u @ np.diag(sign) @ vt
    scale = np.sum(s * sign) / variance
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid face alignment scale")
    return np.column_stack(
        (scale * rotation, TARGET_POINTS.mean(0) - scale * rotation @ source.mean(0))
    )


def align_face(image, keypoints):
    image_list(image)
    return cv2.warpAffine(
        image,
        alignment_matrix(keypoints),
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
