"""
Модуль для извлечения landmarks из MediaPipe.
"""

from typing import Tuple, List
import constants


def get_eye_points(
    landmarks: any,
    image_shape: Tuple[int, int]
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], 
           List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Извлекает координаты точек глаз и зрачков.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        image_shape: Размеры изображения (высота, ширина).

    Возвращает:
        Tuple[List[Tuple[int, int]], ...]: 
            (левые_точки_глаза, правые_точки_глаза, левый_зрачок, правый_зрачок)
    """
    height, width = image_shape[:2]
    
    left_eye_points = []
    right_eye_points = []
    left_iris_points = []
    right_iris_points = []

    for idx in constants.LEFT_EYE_INDICES:
        landmark = landmarks.landmark[idx]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        left_eye_points.append((x, y))

    for idx in constants.RIGHT_EYE_INDICES:
        landmark = landmarks.landmark[idx]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        right_eye_points.append((x, y))

    for idx in constants.LEFT_IRIS_INDICES:
        landmark = landmarks.landmark[idx]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        left_iris_points.append((x, y))

    for idx in constants.RIGHT_IRIS_INDICES:
        landmark = landmarks.landmark[idx]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        right_iris_points.append((x, y))

    return left_eye_points, right_eye_points, left_iris_points, right_iris_points

