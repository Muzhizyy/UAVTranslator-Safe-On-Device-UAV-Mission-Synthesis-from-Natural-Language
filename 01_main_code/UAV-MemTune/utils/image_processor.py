"""
Image processing utilities for UAV-VLA-Agent-Nano
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import logging
import os

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Image processing utilities for UAV system"""

    @staticmethod
    def draw_detected_objects(
        image_path: str,
        objects_found: List[Dict[str, Any]],
        output_path: str,
        circle_radius: int = 5,
        circle_color: Tuple[int, int, int] = (0, 0, 255),  # Red in BGR
        line_color: Tuple[int, int, int] = (0, 255, 0),    # Green in BGR
        thickness: int = 2,
        coordinate_type: str = "pixel"  # "percentage" or "pixel"
    ) -> Optional[np.ndarray]:
        """
        Draw circles at detected object positions and connect them with lines.

        Args:
            image_path: Path to the input image
            objects_found: List of detected objects with coordinates
            output_path: Path to save the output image
            circle_radius: Radius of the circles to draw
            circle_color: Color of the circles in BGR format
            line_color: Color of the connecting lines in BGR format
            thickness: Thickness of circles and lines
            coordinate_type: Type of coordinates ("percentage" or "pixel")

        Returns:
            Modified image as numpy array, or None if processing fails
        """
        try:
            # Validate input
            if not os.path.exists(image_path):
                logger.warning(f"Image not found: {image_path}")
                return None

            if not objects_found:
                logger.warning("No objects found to draw")
                return None

            # Read the image
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Failed to read image: {image_path}")
                return None

            # Get image dimensions
            height, width = image.shape[:2]

            # Extract and validate points
            points = []
            for i, obj in enumerate(objects_found):
                try:
                    coords = obj.get("coordinates", [])
                    if len(coords) >= 2:
                        x, y = coords[0], coords[1]

                        # Convert coordinates based on type
                        if coordinate_type == "percentage":
                            # Convert percentage to pixel coordinates
                            x_pixel = int((x / 100.0) * width)
                            y_pixel = int((y / 100.0) * height)
                        elif coordinate_type == "pixel":
                            # Use pixel coordinates directly
                            x_pixel = int(x)
                            y_pixel = int(y)
                        else:
                            logger.warning(f"Invalid coordinate type: {coordinate_type}")
                            continue

                        # Validate pixel coordinates are within image bounds
                        x_pixel = max(0, min(x_pixel, width - 1))
                        y_pixel = max(0, min(y_pixel, height - 1))

                        points.append((x_pixel, y_pixel))
                        obj_type = obj.get("type", "object")
                        logger.debug(f"Object {i+1} ({obj_type}): {x:.2f}, {y:.2f} -> pixels: ({x_pixel}, {y_pixel})")

                except (KeyError, ValueError, TypeError) as e:
                    logger.warning(f"Invalid object data: {obj}, Error: {e}")
                    continue

            if not points:
                logger.warning("No valid points found in objects")
                return None

            # Draw circles at each point with object type labels
            for i, point in enumerate(points):
                cv2.circle(image, point, circle_radius, circle_color, thickness)

                # Add object type label if available
                if i < len(objects_found):
                    obj_type = objects_found[i].get("type", "object")
                    label = f"{i+1}:{obj_type}"
                    cv2.putText(image, label, (point[0] + 10, point[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Draw lines connecting points in sequence
            for i in range(len(points) - 1):
                cv2.line(image, points[i], points[i + 1], line_color, thickness)

            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Save the image
            cv2.imwrite(output_path, image)
            logger.info(f"Saved annotated image to: {output_path}")

            return image

        except Exception as e:
            logger.error(f"Error processing image: {e}")
            return None

    @staticmethod
    def create_identified_output_path(config, base_filename: str) -> str:
        """Create output path for identified images"""
        output_dir = config.get('paths.output_dir', './output')
        identified_dir = os.path.join(output_dir, 'identified')
        os.makedirs(identified_dir, exist_ok=True)

        return os.path.join(identified_dir, f"identified_{base_filename}.jpg")