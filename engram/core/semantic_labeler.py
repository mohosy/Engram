"""
Semantic Labeler — the perception pipeline.

Takes RGB + depth images, detects objects with YOLOv8,
generates CLIP embeddings, and returns 3D-positioned detections.

This module is STATELESS and has NO ROS dependency.
Input: numpy arrays. Output: list of Detection objects.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from engram.core.models import BoundingBox2D, Detection, Position3D

logger = logging.getLogger(__name__)


@dataclass
class CameraIntrinsics:
    """Pinhole camera model parameters."""
    fx: float  # focal length x (pixels)
    fy: float  # focal length y (pixels)
    cx: float  # principal point x (pixels)
    cy: float  # principal point y (pixels)

    @classmethod
    def from_camera_info(cls, camera_info_dict: dict) -> CameraIntrinsics:
        """Create from a ROS CameraInfo-style dict with a K matrix."""
        K = camera_info_dict["K"]
        return cls(fx=K[0], fy=K[4], cx=K[2], cy=K[5])

    @classmethod
    def default_sim(cls) -> CameraIntrinsics:
        """Default intrinsics for a typical Gazebo simulated camera (640x480)."""
        return cls(fx=554.25, fy=554.25, cx=320.0, cy=240.0)


class SemanticLabeler:
    """
    Detects objects in RGB images, computes 3D positions from depth,
    and generates semantic CLIP embeddings for each detection.

    Usage:
        labeler = SemanticLabeler()
        detections = labeler.process_frame(rgb_image, depth_image, intrinsics)
    """

    def __init__(
        self,
        yolo_model: str = "yolov8n.pt",
        clip_model: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
        confidence_threshold: float = 0.4,
        device: str = "cpu",
    ):
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._yolo = None
        self._clip_model = None
        self._clip_preprocess = None
        self._tokenizer = None

        # Lazy-load config
        self._yolo_model_name = yolo_model
        self._clip_model_name = clip_model
        self._clip_pretrained = clip_pretrained
        self._loaded = False

    def _lazy_load(self) -> None:
        """Load models on first use (saves startup time)."""
        if self._loaded:
            return

        logger.info("Loading YOLOv8 model: %s", self._yolo_model_name)
        from ultralytics import YOLO
        self._yolo = YOLO(self._yolo_model_name)

        logger.info("Loading CLIP model: %s", self._clip_model_name)
        import open_clip
        self._clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
            self._clip_model_name,
            pretrained=self._clip_pretrained,
            device=self._device,
        )
        self._tokenizer = open_clip.get_tokenizer(self._clip_model_name)
        self._clip_model.eval()

        self._loaded = True
        logger.info("Models loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
        robot_id: str = "default",
        transform_to_map: Optional[np.ndarray] = None,
    ) -> list[Detection]:
        """
        Process a single RGB-D frame and return detected objects.

        Args:
            rgb: RGB image (H, W, 3) uint8
            depth: Depth image (H, W) float32, meters
            intrinsics: Camera intrinsic parameters
            robot_id: ID of the robot that captured this frame
            transform_to_map: 4x4 homogeneous transform from camera to map frame.
                              If None, positions are in camera frame.

        Returns:
            List of Detection objects with 3D positions and CLIP embeddings.
        """
        self._lazy_load()

        t0 = time.perf_counter()

        # Step 1: YOLO detection
        yolo_results = self._yolo(rgb, verbose=False, conf=self._confidence_threshold)
        boxes = yolo_results[0].boxes

        if len(boxes) == 0:
            return []

        detections = []
        for box in boxes:
            # Extract bounding box
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            label = self._yolo.names[cls_id]

            bbox = BoundingBox2D(x_min=int(x1), y_min=int(y1), x_max=int(x2), y_max=int(y2))

            # Step 2: Compute 3D position from depth
            position_cam = self._pixel_to_3d(bbox, depth, intrinsics)
            if position_cam is None:
                continue  # invalid depth

            # Transform to map frame if transform is provided
            if transform_to_map is not None:
                position_map = self._transform_point(position_cam, transform_to_map)
            else:
                position_map = position_cam

            # Step 3: CLIP embedding for the cropped region
            embedding = self._compute_clip_embedding(rgb, bbox)

            detections.append(Detection(
                label=label,
                confidence=conf,
                bbox=bbox,
                position=position_map,
                embedding=embedding,
                robot_id=robot_id,
            ))

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(
            "Processed frame: %d detections in %.1f ms",
            len(detections),
            elapsed_ms,
        )
        return detections

    def encode_text(self, text: str) -> list[float]:
        """
        Encode a text query into a CLIP embedding vector.
        Used for querying memory by natural language.
        """
        self._lazy_load()
        import torch

        tokens = self._tokenizer([text]).to(self._device)
        with torch.no_grad():
            text_features = self._clip_model.encode_text(tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features[0].cpu().numpy().tolist()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _pixel_to_3d(
        self,
        bbox: BoundingBox2D,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> Optional[Position3D]:
        """Convert a 2D bounding box + depth image to a 3D point."""
        cx, cy = bbox.center

        # Sample depth in a small region around center (robust to noise)
        margin = 5
        y_lo = max(0, cy - margin)
        y_hi = min(depth.shape[0], cy + margin)
        x_lo = max(0, cx - margin)
        x_hi = min(depth.shape[1], cx + margin)

        depth_patch = depth[y_lo:y_hi, x_lo:x_hi]

        # Filter out invalid depth values (0, inf, nan)
        valid = depth_patch[(depth_patch > 0.1) & (depth_patch < 20.0) & np.isfinite(depth_patch)]
        if len(valid) == 0:
            return None

        z = float(np.median(valid))

        # Pinhole camera model: back-project to 3D
        x = (cx - intrinsics.cx) * z / intrinsics.fx
        y = (cy - intrinsics.cy) * z / intrinsics.fy

        return Position3D(x=x, y=y, z=z)

    def _transform_point(
        self,
        point: Position3D,
        transform: np.ndarray,
    ) -> Position3D:
        """Apply a 4x4 homogeneous transform to a 3D point."""
        p = np.array([point.x, point.y, point.z, 1.0])
        p_transformed = transform @ p
        return Position3D(
            x=float(p_transformed[0]),
            y=float(p_transformed[1]),
            z=float(p_transformed[2]),
        )

    def _compute_clip_embedding(
        self,
        rgb: np.ndarray,
        bbox: BoundingBox2D,
    ) -> list[float]:
        """Crop the detected region and compute its CLIP embedding."""
        import torch
        from PIL import Image

        # Crop and resize for CLIP
        crop = rgb[bbox.y_min:bbox.y_max, bbox.x_min:bbox.x_max]
        if crop.size == 0:
            # Fallback: use full image
            crop = rgb

        # Convert BGR (OpenCV) to RGB (PIL) if needed
        pil_image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # Preprocess for CLIP
        image_input = self._clip_preprocess(pil_image).unsqueeze(0).to(self._device)

        with torch.no_grad():
            image_features = self._clip_model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

        return image_features[0].cpu().numpy().tolist()
