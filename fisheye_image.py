"""鱼眼去畸变与比例裁剪。

推理客户端和 bag 转 LeRobot 必须调用这里的同一套实现，保证训练图像和
推理图像的几何一致。去畸变使用 OpenCV Kannala-Brandt（``cv2.fisheye``），
输出分辨率与输入相同；裁剪在去畸变之后按比例进行。
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class UndistortParams:
    """Kannala-Brandt 鱼眼内参。"""

    K: np.ndarray
    D: np.ndarray
    scale: float = 1.0


def load_calibration(calib_yaml) -> UndistortParams:
    """读取标定 yaml 的 K (3x3) 和 D (4,)。"""
    calib_yaml = Path(calib_yaml)
    if not calib_yaml.is_file():
        raise FileNotFoundError(f"标定文件不存在: {calib_yaml}")

    try:
        with calib_yaml.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exception:
        raise ValueError(f"标定文件无法解析: {calib_yaml}") from exception
    if not isinstance(data, dict) or "K" not in data or "D" not in data:
        raise ValueError(f"标定文件缺少 K 或 D: {calib_yaml}")

    camera_matrix = np.array(data["K"], dtype=np.float64)
    distortion = np.array(data["D"], dtype=np.float64).reshape(-1)
    if camera_matrix.shape != (3, 3):
        raise ValueError(f"K 矩阵形状应为 (3,3)，实际为 {camera_matrix.shape}")
    if distortion.shape[0] != 4:
        raise ValueError(f"D 畸变系数应为 4 个，实际为 {distortion.shape[0]}")
    return UndistortParams(K=camera_matrix, D=distortion, scale=1.0)


class Undistorter:
    """加载一次标定并缓存 remap 表。"""

    def __init__(self, calib_yaml, calib_size=(1920, 1080), scale=1.0):
        self.params = load_calibration(calib_yaml)
        self.params.scale = float(scale)
        self._calib_size = (int(calib_size[0]), int(calib_size[1]))
        if self._calib_size[0] <= 0 or self._calib_size[1] <= 0:
            raise ValueError(f"标定尺寸必须为正: {self._calib_size}")
        self._maps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _maps_for(self, height: int, width: int, crop=None):
        x0, y0, x1, y1 = crop or (0, 0, width, height)
        out_w, out_h = x1 - x0, y1 - y0
        key = (height, width, x0, y0, out_w, out_h)
        if key not in self._maps:
            camera_matrix, new_matrix, out_w, out_h = self._scaled_intrinsics(
                height, width, crop
            )
            self._maps[key] = cv2.fisheye.initUndistortRectifyMap(
                camera_matrix,
                self.params.D.reshape(4, 1),
                np.eye(3),
                new_matrix,
                (out_w, out_h),
                cv2.CV_16SC2,
            )
        return self._maps[key]

    def _scaled_intrinsics(self, height: int, width: int, crop=None):
        """按输入尺寸与裁剪框算 (camera_matrix, new_matrix, out_w, out_h)。

        K 按输入/标定尺寸比例缩放；scale 只放大 fx/fy、主点不动；
        裁剪框通过平移 new_K 的主点融合进映射，只算裁剪区像素。
        """
        x0, y0, x1, y1 = crop or (0, 0, width, height)
        camera_matrix = self.params.K.copy()
        # 输入尺寸与标定尺寸不同时按比例缩放内参，否则 remap 会整体错位。
        if (width, height) != self._calib_size:
            scale_x = width / self._calib_size[0]
            scale_y = height / self._calib_size[1]
            camera_matrix[0, 0] *= scale_x
            camera_matrix[1, 1] *= scale_y
            camera_matrix[0, 2] *= scale_x
            camera_matrix[1, 2] *= scale_y
        new_matrix = camera_matrix.copy()
        # scale 只放大 fx/fy，主点保持不动。
        if self.params.scale != 1.0:
            new_matrix[0, 0] *= self.params.scale
            new_matrix[1, 1] *= self.params.scale
        new_matrix[0, 2] -= x0
        new_matrix[1, 2] -= y0
        return camera_matrix, new_matrix, x1 - x0, y1 - y0

    def float_maps(self, height: int, width: int, crop=None):
        """返回 float32 的采样坐标 (map_x, map_y)，尺寸为裁剪后的输出大小。

        与 apply() 使用同一套内参/裁剪规则，供 GPU（torch grid_sample）复用。
        """
        camera_matrix, new_matrix, out_w, out_h = self._scaled_intrinsics(
            height, width, crop
        )
        return cv2.fisheye.initUndistortRectifyMap(
            camera_matrix,
            self.params.D.reshape(4, 1),
            np.eye(3),
            new_matrix,
            (out_w, out_h),
            cv2.CV_32FC1,
        )

    def apply(self, bgr: np.ndarray, crop=None) -> np.ndarray:
        height, width = bgr.shape[:2]
        map_xy, map_alpha = self._maps_for(height, width, crop)
        return cv2.remap(
            bgr,
            map_xy,
            map_alpha,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )


def crop_box_pixels(
    box_ratio, width: int, height: int, minimum: int = 32
) -> tuple[int, int, int, int]:
    """比例裁剪框 (left, top, right, bottom) -> 像素 (x0, y0, x1, y1)。

    x1/y1 是开区间上界。
    """
    if len(box_ratio) != 4:
        raise ValueError(
            f"crop_ratio 需要 4 个值 (left,top,right,bottom)，收到: {box_ratio}"
        )
    left, top, right, bottom = (float(value) for value in box_ratio)
    for name, value in zip(
        ("left", "top", "right", "bottom"), (left, top, right, bottom)
    ):
        if not 0.0 <= value < 1.0:
            raise ValueError(f"crop_ratio.{name} 必须在 [0,1) 内，收到: {value}")
    if left + right >= 1.0 or top + bottom >= 1.0:
        raise ValueError(
            f"crop_ratio 左右/上下之和必须小于 1，收到 left+right={left + right:.3f} "
            f"top+bottom={top + bottom:.3f}"
        )
    x0, y0 = int(round(left * width)), int(round(top * height))
    x1 = int(round((1.0 - right) * width))
    y1 = int(round((1.0 - bottom) * height))
    if x1 - x0 < minimum or y1 - y0 < minimum:
        raise ValueError(
            f"裁剪后尺寸过小: {x1 - x0}x{y1 - y0}（每边至少 {minimum} 像素）"
        )
    return x0, y0, x1, y1


def crop_image(bgr: np.ndarray, box_ratio) -> np.ndarray:
    """按比例裁剪。全 0 视为不裁剪，原样返回。"""
    if box_ratio is None or all(float(value) == 0.0 for value in box_ratio):
        return bgr
    height, width = bgr.shape[:2]
    x0, y0, x1, y1 = crop_box_pixels(box_ratio, width, height)
    return np.ascontiguousarray(bgr[y0:y1, x0:x1])
