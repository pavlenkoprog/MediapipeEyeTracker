"""
Модуль для оценки положения головы (head pose estimation).
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import constants


class HeadPoseEstimator:
    """
    Класс для оценки положения головы с использованием solvePnP.
    """

    def __init__(self) -> None:
        """
        Инициализирует параметры для head pose estimation.
        """
        # Калибровка камеры (примерные значения, можно улучшить калибровкой)
        self.image_shape: Optional[Tuple[int, int]] = None
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None

    def _init_camera_params(self, image_shape: Tuple[int, int]) -> None:
        """
        Инициализирует параметры камеры для head pose estimation.

        Параметры:
            image_shape: Размеры изображения (высота, ширина).
        """
        if self.image_shape == image_shape and self.camera_matrix is not None:
            return

        self.image_shape = image_shape
        height, width = image_shape[:2]

        # Примерная калибровка камеры (можно улучшить реальной калибровкой)
        focal_length = width
        center_x = width / 2.0
        center_y = height / 2.0

        self.camera_matrix = np.array([
            [focal_length, 0, center_x],
            [0, focal_length, center_y],
            [0, 0, 1]
        ], dtype=np.float64)

        self.dist_coeffs = np.zeros((4, 1))  # Нет искажений

    def estimate_head_pose(
        self,
        landmarks: any,
        image_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Оценивает позицию головы (head pose) используя solvePnP.

        Параметры:
            landmarks: Объект landmarks из MediaPipe.
            image_shape: Размеры изображения (высота, ширина).

        Возвращает:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: 
                (rotation_vector, translation_vector, rotation_matrix)
        """
        self._init_camera_params(image_shape)
        height, width = image_shape[:2]

        # Получаем 2D координаты выбранных точек лица
        image_points = []
        model_points = []

        # Используем более надежные точки
        landmark_indices = constants.FACE_LANDMARK_INDICES
        
        for i, idx in enumerate(landmark_indices):
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                # 2D координаты в пикселях
                image_points.append([landmark.x * width, landmark.y * height])
                # Используем упрощенную 3D модель
                model_points.append(constants.FACE_3D_MODEL[i % len(constants.FACE_3D_MODEL)])

        image_points = np.array(image_points, dtype=np.float64)
        model_points = np.array(model_points, dtype=np.float64)

        # Решаем PnP задачу
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            # Возвращаем значения по умолчанию
            rotation_vector = np.zeros(3, dtype=np.float64)
            translation_vector = np.zeros(3, dtype=np.float64)

        # Преобразуем rotation vector в rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        return rotation_vector, translation_vector, rotation_matrix

