"""Runtime inference of the compact ring segmenter through OpenCV DNN.

The model is an ONNX file produced by ``scripts/train_ring_segmentation.py``.
It is loaded with OpenCV (already a runtime dependency); PyTorch is not
needed. Inference runs at native resolution over the whole frame, in
overlapping tiles to bound memory, padded to a multiple of the network
stride; the result is cropped back so every output pixel aligns with the
original pixel.

Uncertainty combines two components:

* disagreement between the prediction and its horizontally flipped
  counterpart (test-time augmentation), and
* the Bernoulli entropy of the averaged centreline probability.

Neither is a calibrated probability of error.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .ridge import normalised_input

STRIDE = 8
# Inference tile and overlap (pixels, multiples of STRIDE): a memory bound,
# not an image-specific setting.
TILE = 512
TILE_MARGIN = 64


class ModelUnavailableError(RuntimeError):
    """The configured model file is missing or cannot be loaded.

    ``str(error)`` names the file for local use; ``public_message`` names
    only the cause and is safe to return to API clients.
    """

    def __init__(self, message: str, public_message: str) -> None:
        super().__init__(message)
        self.public_message = public_message


@dataclass(frozen=True)
class SegmentationMaps:
    centreline_probability: np.ndarray  # float32 (H, W), 0-1
    pattern_probability: np.ndarray  # float32 (H, W), 0-1
    uncertainty: np.ndarray  # float32 (H, W), 0-1


@dataclass(frozen=True)
class RingSegmentationModel:
    path: Path
    sha256: str
    _net: cv2.dnn.Net

    @classmethod
    def load(cls, path: str | Path) -> RingSegmentationModel:
        model_path = Path(path)
        if not model_path.is_file():
            raise ModelUnavailableError(
                f"Ring segmentation model not found at {model_path}. Train and "
                "export one with scripts/train_ring_segmentation.py, or use the "
                "classical ridge detector.",
                "The configured ring segmentation model file was not found. "
                "Train and export one with scripts/train_ring_segmentation.py, "
                "or set ring_extraction.detector to 'classical'.",
            )
        data = model_path.read_bytes()
        try:
            # A uint8 array buffer: passing raw bytes crashes OpenCV 5.0.
            net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
        except cv2.error as exc:  # pragma: no cover - depends on file contents
            raise ModelUnavailableError(
                f"Cannot load model {model_path}: {exc}",
                "The configured ring segmentation model file cannot be loaded.",
            ) from exc
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        return cls(model_path, hashlib.sha256(data).hexdigest(), net)

    def _forward(self, inputs: np.ndarray) -> np.ndarray:
        self._net.setInput(inputs[None].astype(np.float32))
        return self._net.forward()[0]

    def _logits(self, inputs: np.ndarray) -> np.ndarray:
        """Network logits, computed in overlapping stride-aligned tiles.

        Tiling bounds peak memory independently of the frame size. Each tile
        is extended by ``TILE_MARGIN`` on every side where the image
        continues, and only its centre is kept, so the output matches
        full-frame inference up to the receptive field beyond the margin.
        """

        _, height, width = inputs.shape
        if height <= TILE + 2 * TILE_MARGIN and width <= TILE + 2 * TILE_MARGIN:
            return self._forward(inputs)
        output = None
        for top in range(0, height, TILE):
            for left in range(0, width, TILE):
                y0, x0 = max(0, top - TILE_MARGIN), max(0, left - TILE_MARGIN)
                y1 = min(height, top + TILE + TILE_MARGIN)
                x1 = min(width, left + TILE + TILE_MARGIN)
                logits = self._forward(np.ascontiguousarray(inputs[:, y0:y1, x0:x1]))
                if output is None:
                    output = np.empty((logits.shape[0], height, width), np.float32)
                bottom, right = min(height, top + TILE), min(width, left + TILE)
                output[:, top:bottom, left:right] = logits[
                    :, top - y0 : bottom - y0, left - x0 : right - x0
                ]
        return output

    def predict(self, image: np.ndarray, flip_tta: bool = True) -> SegmentationMaps:
        inputs = normalised_input(image)
        _, height, width = inputs.shape
        pad_y = (-height) % STRIDE
        pad_x = (-width) % STRIDE
        if pad_y or pad_x:
            inputs = np.stack(
                [
                    cv2.copyMakeBorder(c, 0, pad_y, 0, pad_x, cv2.BORDER_REFLECT)
                    for c in inputs
                ]
            )
        logits = self._logits(inputs)
        probability = _sigmoid(logits)
        if flip_tta:
            flipped = _sigmoid(self._logits(np.ascontiguousarray(inputs[:, :, ::-1])))[
                :, :, ::-1
            ]
            disagreement = np.abs(probability[0] - flipped[0])
            probability = 0.5 * (probability + flipped)
        else:
            disagreement = np.zeros_like(probability[0])
        centre = probability[0, :height, :width]
        pattern = probability[1, :height, :width]
        entropy = _binary_entropy(centre)
        uncertainty = np.clip(
            np.maximum(disagreement[:height, :width] * 2.0, entropy), 0, 1
        )
        return SegmentationMaps(
            centre.astype(np.float32),
            pattern.astype(np.float32),
            uncertainty.astype(np.float32),
        )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def _binary_entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


_CACHE: dict[tuple[str, int, int], RingSegmentationModel] = {}


def load_cached_model(
    path: str | Path, expected_sha256: str | None = None
) -> RingSegmentationModel:
    """Load a model once per (path, size, modification time).

    When ``expected_sha256`` is given, a file with different contents is refused
    so a result can never be attributed to the wrong weights.
    """

    model_path = Path(path).resolve()
    if not model_path.is_file():
        return RingSegmentationModel.load(model_path)  # raises with guidance
    stat = model_path.stat()
    key = (str(model_path), stat.st_size, stat.st_mtime_ns)
    model = _CACHE.get(key)
    if model is None:
        model = RingSegmentationModel.load(model_path)
        _CACHE.clear()
        _CACHE[key] = model
    if expected_sha256 is not None and model.sha256 != expected_sha256:
        raise ModelUnavailableError(
            f"Ring segmentation model at {model_path} has sha256 {model.sha256}, "
            f"but the configuration requires {expected_sha256}.",
            "The ring segmentation model does not match the sha256 required by "
            "the configuration (ring_extraction.model_sha256).",
        )
    return model
