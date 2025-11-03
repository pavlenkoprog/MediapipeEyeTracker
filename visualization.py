"""
Модуль для визуализации точек глаз и векторов взгляда.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from geometry import rotation_matrix_to_euler


def get_eye_key_points_2d(
    landmarks: any,
    image_shape: Tuple[int, int],
    inner_corner_idx: int,
    outer_corner_idx: int,
    upper_lid_idx: Optional[int] = None
) -> Tuple[Tuple[int, int], Tuple[int, int], Optional[Tuple[int, int]], Tuple[int, int]]:
    """
    Получает ключевые точки глаза для вычисления центра в 2D.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        image_shape: Размеры изображения (высота, ширина).
        inner_corner_idx: Индекс внутреннего угла глаза.
        outer_corner_idx: Индекс внешнего угла глаза.
        upper_lid_idx: Индекс верхней точки века (опционально).

    Возвращает:
        Tuple[Tuple[int, int], Tuple[int, int], Optional[Tuple[int, int]], Tuple[int, int]]:
            (inner_corner_2d, outer_corner_2d, upper_lid_2d или None, eye_midpoint_2d)
    """
    height, width = image_shape[:2]

    inner_corner = landmarks.landmark[inner_corner_idx]
    outer_corner = landmarks.landmark[outer_corner_idx]

    inner_2d = (int(inner_corner.x * width), int(inner_corner.y * height))
    outer_2d = (int(outer_corner.x * width), int(outer_corner.y * height))

    # Вычисляем середину между углами (eye_midpoint)
    eye_midpoint_2d = (
        (inner_2d[0] + outer_2d[0]) // 2,
        (inner_2d[1] + outer_2d[1]) // 2
    )

    upper_lid_2d = None
    if upper_lid_idx is not None and upper_lid_idx < len(landmarks.landmark):
        upper_lid = landmarks.landmark[upper_lid_idx]
        upper_lid_2d = (int(upper_lid.x * width), int(upper_lid.y * height))

    return inner_2d, outer_2d, upper_lid_2d, eye_midpoint_2d


def draw_eye_points(
    image: np.ndarray,
    left_inner_corner: Tuple[int, int],
    left_outer_corner: Tuple[int, int],
    left_upper_lid: Optional[Tuple[int, int]],
    left_eye_midpoint: Tuple[int, int],
    right_inner_corner: Tuple[int, int],
    right_outer_corner: Tuple[int, int],
    right_upper_lid: Optional[Tuple[int, int]],
    right_eye_midpoint: Tuple[int, int],
    left_iris_center: Optional[Tuple[int, int]] = None,
    right_iris_center: Optional[Tuple[int, int]] = None,
    left_eyeball_center: Optional[Tuple[int, int]] = None,
    right_eyeball_center: Optional[Tuple[int, int]] = None,
    head_pose: Optional[Tuple] = None
) -> np.ndarray:
    """
    Отрисовывает ключевые точки для вычисления центра глаза и линии.

    Параметры:
        image: Изображение для отрисовки.
        left_inner_corner: Внутренний угол левого глаза.
        left_outer_corner: Внешний угол левого глаза.
        left_upper_lid: Верхняя точка века левого глаза.
        left_eye_midpoint: Середина глазной щели левого глаза.
        right_inner_corner: Внутренний угол правого глаза.
        right_outer_corner: Внешний угол правого глаза.
        right_upper_lid: Верхняя точка века правого глаза.
        right_eye_midpoint: Середина глазной щели правого глаза.
        left_iris_center: Центр зрачка левого глаза.
        right_iris_center: Центр зрачка правого глаза.
        left_eyeball_center: Центр глазного яблока левого глаза.
        right_eyeball_center: Центр глазного яблока правого глаза.
        head_pose: Кортеж (rotation_vector, translation_vector, rotation_matrix) для отображения head pose.

    Возвращает:
        np.ndarray: Изображение с нарисованными точками.
    """
    # Рисуем ключевые точки левого глаза (зеленым цветом) - мелкие точки
    cv2.circle(image, left_inner_corner, 2, (0, 255, 0), -1)
    cv2.circle(image, left_outer_corner, 2, (0, 255, 0), -1)
    if left_upper_lid is not None:
        cv2.circle(image, left_upper_lid, 2, (0, 255, 0), -1)

    # Рисуем ключевые точки правого глаза (зеленым цветом) - мелкие точки
    cv2.circle(image, right_inner_corner, 2, (0, 255, 0), -1)
    cv2.circle(image, right_outer_corner, 2, (0, 255, 0), -1)
    if right_upper_lid is not None:
        cv2.circle(image, right_upper_lid, 2, (0, 255, 0), -1)

    # Рисуем линии, определяющие центр глаза (левый глаз)
    # Линия между внутренним и внешним углом (определяет глазную щель)
    cv2.line(image, left_inner_corner, left_outer_corner, (0, 255, 255), 1)
    
    # Точка середины глазной щели
    cv2.circle(image, left_eye_midpoint, 2, (255, 255, 0), -1)
    
    # Если есть верхняя точка века, рисуем треугольник (плоскость глаза)
    if left_upper_lid is not None:
        cv2.line(image, left_inner_corner, left_upper_lid, (0, 255, 255), 1)
        cv2.line(image, left_outer_corner, left_upper_lid, (0, 255, 255), 1)
    
    # Линия от середины глазной щели к центру глазного яблока (смещение внутрь)
    if left_eyeball_center is not None:
        cv2.line(image, left_eye_midpoint, left_eyeball_center, (255, 0, 255), 1)

    # Рисуем линии, определяющие центр глаза (правый глаз)
    # Линия между внутренним и внешним углом (определяет глазную щель)
    cv2.line(image, right_inner_corner, right_outer_corner, (0, 255, 255), 1)
    
    # Точка середины глазной щели
    cv2.circle(image, right_eye_midpoint, 2, (255, 255, 0), -1)
    
    # Если есть верхняя точка века, рисуем треугольник (плоскость глаза)
    if right_upper_lid is not None:
        cv2.line(image, right_inner_corner, right_upper_lid, (0, 255, 255), 1)
        cv2.line(image, right_outer_corner, right_upper_lid, (0, 255, 255), 1)
    
    # Линия от середины глазной щели к центру глазного яблока (смещение внутрь)
    if right_eyeball_center is not None:
        cv2.line(image, right_eye_midpoint, right_eyeball_center, (255, 0, 255), 1)

    # Рисуем центр зрачка левого глаза (синим цветом) - мелкие точки
    if left_iris_center is not None:
        cv2.circle(image, left_iris_center, 3, (255, 0, 0), -1)

    # Рисуем центр зрачка правого глаза (синим цветом) - мелкие точки
    if right_iris_center is not None:
        cv2.circle(image, right_iris_center, 3, (255, 0, 0), -1)

    # Рисуем центр глазного яблока левого глаза (красным цветом) - мелкие точки
    if left_eyeball_center is not None:
        cv2.circle(image, left_eyeball_center, 3, (0, 0, 255), -1)

    # Рисуем центр глазного яблока правого глаза (красным цветом) - мелкие точки
    if right_eyeball_center is not None:
        cv2.circle(image, right_eyeball_center, 3, (0, 0, 255), -1)

    # Рисуем линию от центра глазного яблока к центру зрачка и далее (желтым цветом)
    if (left_eyeball_center is not None and left_iris_center is not None):
        direction = np.array(left_iris_center, dtype=np.float64) - np.array(left_eyeball_center, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
            extended_point = (
                int(left_iris_center[0] + direction[0] * 500),
                int(left_iris_center[1] + direction[1] * 500)
            )
            cv2.line(image, left_eyeball_center, extended_point, (0, 255, 255), 2)

    if (right_eyeball_center is not None and right_iris_center is not None):
        direction = np.array(right_iris_center, dtype=np.float64) - np.array(right_eyeball_center, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
            extended_point = (
                int(right_iris_center[0] + direction[0] * 500),
                int(right_iris_center[1] + direction[1] * 500)
            )
            cv2.line(image, right_eyeball_center, extended_point, (0, 255, 255), 2)

    # Отображаем информацию о head pose (если доступна)
    if head_pose is not None:
        _, _, rotation_matrix = head_pose
        yaw, pitch, roll = rotation_matrix_to_euler(rotation_matrix)
        
        # Отображаем углы поворота головы
        pose_text = f"Yaw: {yaw:.1f}  Pitch: {pitch:.1f}  Roll: {roll:.1f}"
        cv2.putText(image, pose_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return image

