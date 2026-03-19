"""
Coordinate Converter Module for UAV-VLA-Agent-Nano

This module provides functionality to transform coordinates between pixel,
percentage, and latitude/longitude formats using reference points from satellite images.
Adapted from the original UAV-VLA-Agent project.
"""

import pandas as pd
import cv2
import numpy as np
from typing import Dict, Tuple, Any, List, Optional, Union
import logging
import os

logger = logging.getLogger(__name__)


class CoordinateConverter:
    """Coordinate converter for UAV system"""

    def __init__(self, coordinates_csv_path: str = None):
        """
        Initialize coordinate converter

        Args:
            coordinates_csv_path: Path to the CSV file containing corner coordinates
        """
        self.coordinates_csv_path = coordinates_csv_path or self._get_default_csv_path()
        self.coordinates_dict = self._load_coordinates()

    def _get_default_csv_path(self) -> str:
        """Get default coordinates CSV file path"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, '..', 'data', 'parsed_coordinates.csv')

    def _load_coordinates(self) -> Dict[str, Tuple[float, float, float, float]]:
        """Load corner coordinates from CSV file"""
        try:
            if not os.path.exists(self.coordinates_csv_path):
                logger.warning(f"Coordinates CSV not found: {self.coordinates_csv_path}")
                return {}

            df = pd.read_csv(self.coordinates_csv_path)
            coordinates_dict = {}

            for _, row in df.iterrows():
                image_name = str(row['Image'])
                # Remove .jpg extension if present for consistent key naming
                if image_name.endswith('.jpg'):
                    image_name = image_name[:-4]

                nw_lat = float(row['NW Corner Lat'])
                nw_lon = float(row['NW Corner Long'])
                se_lat = float(row['SE Corner Lat'])
                se_lon = float(row['SE Corner Long'])

                coordinates_dict[image_name] = (nw_lat, nw_lon, se_lat, se_lon)

            logger.info(f"Loaded coordinates for {len(coordinates_dict)} images")
            return coordinates_dict

        except Exception as e:
            logger.error(f"Error loading coordinates: {e}")
            return {}

    # def get_image_dimensions(self, image_path: str) -> Tuple[int, int]:
    #     """Get image dimensions in pixels"""
    #     try:
    #         image = cv2.imread(image_path)
    #         if image is None:
    #             raise ValueError(f"Could not read image: {image_path}")

    #         height, width = image.shape[:2]
    #         return width, height
    #     except Exception as e:
    #         logger.error(f"Error getting image dimensions: {e}")
    #         return 800, 600  # Default dimensions
    def get_image_dimensions(self, image_path: str) -> Tuple[int, int]:
        """
        [Phase 25 Fix] 获取图像尺寸。
        1. 增强路径搜索能力（自动查找常用目录）。
        2. 彻底移除 512x512 默认值，读取失败返回 (0,0) 并打印警告。
        """
        # 1. 定义搜索路径列表
        search_paths = [
            image_path,  # 原样尝试
            os.path.join("data", "images", os.path.basename(image_path)), # data/images
            os.path.join("output", "exploration", os.path.basename(image_path)), # output/exploration
            os.path.join("test_images", os.path.basename(image_path)) # test_images
        ]

        # 2. 遍历尝试读取
        for path in search_paths:
            if os.path.exists(path):
                try:
                    # 仅读取头部信息，不加载完整像素，速度快
                    with open(path, 'rb') as f:
                        # 简单的 PIL 读取 (需要确保已导入 PIL)
                        # from PIL import Image (请确保文件头部引入了 PIL)
                        from PIL import Image
                        img = Image.open(f)
                        return img.size # (width, height)
                except Exception as e:
                    # 如果 PIL 失败，尝试 cv2
                    img = cv2.imread(path)
                    if img is not None:
                        h, w = img.shape[:2]
                        return w, h
        
        # 3. 如果都找不到
        logger.error(f"❌ [Fatal] 无法获取图片尺寸，路径无效: {image_path}")
        # [Critical Change] 绝对不要返回 (512, 512)！
        # 返回 (0, 0) 让后续逻辑抛出错误，或者触发更高级的异常
        return 0, 0

    def pixels_to_percentage(
        self,
        x_pixel: float,
        y_pixel: float,
        img_width: int,
        img_height: int
    ) -> Tuple[float, float]:
        """
        Convert pixel coordinates to percentage coordinates (0-100 range).

        Args:
            x_pixel: X coordinate in pixels
            y_pixel: Y coordinate in pixels
            img_width: Image width in pixels
            img_height: Image height in pixels

        Returns:
            Tuple of (x_percentage, y_percentage) in 0-100 range
        """
        try:
            x_percent = (x_pixel / img_width) * 100
            y_percent = (y_pixel / img_height) * 100
            return x_percent, y_percent
        except Exception as e:
            logger.error(f"Error converting pixels to percentage: {e}")
            return 0.0, 0.0

    def percentage_to_lat_lon(
        self,
        x_percent: float,
        y_percent: float,
        nw_lat: float,
        nw_lon: float,
        se_lat: float,
        se_lon: float
    ) -> Tuple[float, float]:
        """
        Convert percentage-based coordinates to latitude/longitude.

        Args:
            x_percent: X coordinate as percentage (0-100)
            y_percent: Y coordinate as percentage (0-100)
            nw_lat: Northwest corner latitude
            nw_lon: Northwest corner longitude
            se_lat: Southeast corner latitude
            se_lon: Southeast corner longitude

        Returns:
            Tuple of (latitude, longitude)
        """
        try:
            # Calculate the total span of latitude and longitude
            lat_span = nw_lat - se_lat
            lon_span = se_lon - nw_lon

            # Convert percentages to actual coordinates
            lat = nw_lat - (y_percent / 100.0 * lat_span)
            lon = nw_lon + (x_percent / 100.0 * lon_span)

            return lat, lon

        except Exception as e:
            logger.error(f"Error converting percentage to lat/lon: {e}")
            return 0.0, 0.0

    def convert_pixel_coordinates_to_latlon(
        self,
        objects: List[Dict[str, Any]],
        image_path: str,
        image_number: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Convert pixel-based coordinates to latitude/longitude for all objects.
        [Phase 16 Fix] 增加对非数字文件名(如探索地图)的容错支持。
        """
        try:
            # Extract image number from path if not provided
            if image_number is None:
                image_name = os.path.basename(image_path)
                try:
                    # 尝试解析数字文件名 (e.g., "1.jpg" -> 1)
                    if image_name.endswith('.jpg'):
                        image_number = int(image_name[:-4])
                    else:
                        image_number = int(image_name)
                except ValueError:
                    # [Fix] 如果文件名不是数字 (如 "explored_map_final.jpg")
                    # 默认使用底图 ID 1 的坐标系
                    # logger.info(f"文件名 '{image_name}' 非数字，回退使用默认坐标系 (ID: 1)")
                    image_number = 1

            # Get corner coordinates for the specified image
            image_key = str(image_number)
            if image_key not in self.coordinates_dict:
                logger.warning(f"Image {image_key} not found in coordinates dictionary")
                return objects

            nw_lat, nw_lon, se_lat, se_lon = self.coordinates_dict[image_key]

            # Get image dimensions
            img_width, img_height = self.get_image_dimensions(image_path)

            # Process each object
            converted_objects = []
            for i, obj in enumerate(objects):
                try:
                    obj_type = obj.get("type", "object")
                    coords = obj.get("coordinates", [])

                    if len(coords) >= 2:
                        x_pixel, y_pixel = float(coords[0]), float(coords[1])

                        # Convert pixels to percentage first
                        x_percent, y_percent = self.pixels_to_percentage(
                            x_pixel, y_pixel, img_width, img_height
                        )

                        # Convert percentage to lat/lon
                        lat, lon = self.percentage_to_lat_lon(
                            x_percent, y_percent,
                            nw_lat, nw_lon, se_lat, se_lon
                        )

                        converted_obj = {
                            "type": obj_type,
                            "coordinates": [lat, lon],  # Main coordinates as lat/lon
                            "pixel_coordinates": [x_pixel, y_pixel],
                            "percentage_coordinates": [x_percent, y_percent],
                            "lat_lon_coordinates": [lat, lon],
                            "confidence": obj.get("confidence", 0.9)
                        }

                        converted_objects.append(converted_obj)

                        logger.debug(f'Converted object {i+1}: pixel({x_pixel}, {y_pixel}) -> lat/lon({lat:.6f}, {lon:.6f})')

                    else:
                        logger.warning(f"Invalid coordinates for object {i+1}: {coords}")
                        converted_objects.append(obj)

                except Exception as e:
                    logger.error(f"Error processing object {i+1}: {e}")
                    converted_objects.append(obj)

            return converted_objects

        except Exception as e:
            logger.error(f"Error converting pixel coordinates to lat/lon: {e}")
            return objects

    def has_coordinates_for_image(self, image_number: int) -> bool:
        """Check if coordinates are available for the given image number"""
        return str(image_number) in self.coordinates_dict

    def get_coordinates_for_image(self, image_id_or_path: Union[int, str]) -> Optional[Tuple[float, float, float, float]]:
        """
        获取图像地理边界。
        [Phase 23 Logic]
        1. 尝试从 CSV 获取。
        2. 尝试从文件名解析源图片 ID 获取。
        3. 如果都失败，根据图片长宽比生成"无畸变虚拟坐标"。
        """
        image_key = str(image_id_or_path)

        # 1. 处理传入路径的情况
        if isinstance(image_id_or_path, str):
            basename = os.path.basename(image_id_or_path)
            name_no_ext = os.path.splitext(basename)[0]

            # Case A: 或者是数字 (e.g. "1.jpg")
            if name_no_ext.isdigit():
                image_key = name_no_ext

            # Case B: 探索生成的地图 (e.g. "explored_src_sat2.jpg")
            elif "explored_src_" in name_no_ext:
                # 提取 "sat2"
                image_key = name_no_ext.split("explored_src_")[-1]

            # Case C: 其他命名 (e.g. "sat2.jpg")
            else:
                image_key = name_no_ext

        # 2. 尝试查表
        if image_key in self.coordinates_dict:
            return self.coordinates_dict[image_key]

        # 3. [Phase 23 New] 查表失败，启用"自适应虚拟坐标"
        # 此时我们需要读取图片文件来知道它的长宽比
        # 只有当传入的是有效路径时才能做
        if isinstance(image_id_or_path, str) and os.path.exists(image_id_or_path):
            return self._generate_virtual_coordinates(image_id_or_path)

        # 4. 最后的最后，回退到默认
        return self.coordinates_dict.get('1')

    def latlon_to_pixel(self, lat: float, lon: float, image_path: str) -> Tuple[int, int]:
        """
        [New Method] 将地理坐标(Lat, Lon)反算回图像像素坐标(x, y)。
        [Phase 16 Fix] 增加对非数字文件名(如探索地图)的容错支持。
        """
        try:
            # 1. 获取图片尺寸
            img_width, img_height = self.get_image_dimensions(image_path)

            # 2. 获取图片对应的地理范围
            image_name = os.path.basename(image_path)

            # [Fix] 尝试提取 ID，失败则回退到 '1'
            try:
                image_id = image_name.split('.')[0]
                # 简单的数字检查
                int(image_id)
            except ValueError:
                image_id = '67'

            # 如果找不到对应坐标，尝试用默认的 key
            if image_id not in self.coordinates_dict:
                if self.coordinates_dict:
                    image_id = list(self.coordinates_dict.keys())[0]
                else:
                    return 0, 0

            # 获取边界 (max_lat, min_lon, min_lat, max_lon)
            # 注意：这里要跟 _load_coordinates 的存储顺序一致
            max_lat, min_lon, min_lat, max_lon = self.coordinates_dict[image_id]

            # 3. 计算百分比位置
            lat_span = max_lat - min_lat
            if lat_span == 0: return 0, 0
            y_percent = (max_lat - lat) / lat_span

            lon_span = max_lon - min_lon
            if lon_span == 0: return 0, 0
            x_percent = (lon - min_lon) / lon_span

            # 4. 转换为像素
            pixel_x = int(x_percent * img_width)
            pixel_y = int(y_percent * img_height)

            return pixel_x, pixel_y

        except Exception as e:
            logger.warning(f"坐标反算失败: {e}")
            return 0, 0

    # [Insert Helper Method inside CoordinateConverter class or as static]
    def _haversine_distance(self, lat1, lon1, lat2, lon2):
        """计算两点间的地球表面距离 (米)"""
        R = 6371000  # 地球半径 (米)
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)

        a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
        return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    def get_image_gsd(self, image_path: str) -> Tuple[float, float]:
        """
        [Phase 21 New] 计算图像的地面采样距离 (GSD)
        返回: (meters_per_pixel_x, meters_per_pixel_y)
        """
        try:
            # 1. 获取图片尺寸
            width, height = self.get_image_dimensions(image_path)
            if width == 0 or height == 0: return 1.0, 1.0

            # 2. 获取经纬度边界
            # 这里的逻辑需要适配之前提到的非数字文件名回退逻辑
            image_name = os.path.basename(image_path)
            try:
                image_id = image_name.split('.')[0]
                if image_id not in self.coordinates_dict:
                    # 尝试解析数字
                    image_id = str(int(image_id))
            except:
                image_id = '1' # Fallback

            if image_id not in self.coordinates_dict:
                # 最后的兜底：如果没有坐标信息，假设一个默认比例
                # 例如假设图宽 1km
                logger.warning(f"未找到图片坐标信息，使用默认 GSD: {image_path}")
                return 1.0, 1.0

            max_lat, min_lon, min_lat, max_lon = self.coordinates_dict[image_id]

            # 3. 计算物理距离 (米)
            # 宽度: (min_lat+max_lat)/2 处的纬度圈长度
            center_lat = (min_lat + max_lat) / 2
            width_meters = self._haversine_distance(center_lat, min_lon, center_lat, max_lon)

            # 高度: 经线长度
            height_meters = self._haversine_distance(min_lat, min_lon, max_lat, min_lon)

            # 4. 计算 GSD
            gsd_x = width_meters / width
            gsd_y = height_meters / height

            return gsd_x, gsd_y

        except Exception as e:
            logger.error(f"GSD 计算失败: {e}")
            return 1.0, 1.0

    def _generate_virtual_coordinates(self, image_path: str) -> Tuple[float, float, float, float]:
        """
        [Phase 23 New] 根据图片长宽比，生成虚拟的经纬度范围。
        保证 map pixel -> latlon -> map pixel 的转换是无畸变的。
        """
        try:
            w, h = self.get_image_dimensions(image_path)
            if w == 0 or h == 0: return (0,0,0,0)

            # 设定一个虚拟的中心点 (e.g., 42.0, -85.0)
            center_lat, center_lon = 42.0, -85.0

            # 设定一个虚拟的缩放比例 (e.g., 1000像素 = 0.01度)
            scale = 0.00001

            lat_span = h * scale
            lon_span = w * scale

            max_lat = center_lat + lat_span / 2
            min_lat = center_lat - lat_span / 2
            max_lon = center_lon + lon_span / 2
            min_lon = center_lon - lon_span / 2

            logger.info(f"为图片 {os.path.basename(image_path)} 生成自适应虚拟坐标 (Ratio: {w/h:.2f})")
            return (max_lat, min_lon, min_lat, max_lon)

        except Exception as e:
            logger.error(f"虚拟坐标生成失败: {e}")
            return (0,0,0,0)