"""
Вычисления, связанные с глазами: центры зрачков, центры глазных яблок, векторы взгляда.
"""

import numpy as np
from typing import Tuple, List, Optional
import constants
from geometry import compute_plane_normal


def get_iris_center_3d(
    landmarks: any,
    iris_indices: List[int]
) -> Tuple[float, float, float]:
    """
    Вычисляет центр зрачка в 3D пространстве.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        iris_indices: Список индексов точек зрачка.

    Возвращает:
        Tuple[float, float, float]: 3D координаты центра зрачка (x, y, z).
    """
    x_sum = 0.0
    y_sum = 0.0
    z_sum = 0.0

    for idx in iris_indices:
        landmark = landmarks.landmark[idx]
        x_sum += landmark.x
        y_sum += landmark.y
        z_sum += landmark.z

    count = len(iris_indices)
    return (x_sum / count, y_sum / count, z_sum / count)


def compute_eye_plane_normal(
    landmarks: any,
    inner_corner_idx: int,
    outer_corner_idx: int,
    upper_lid_idx: int
) -> np.ndarray:
    """
    Вычисляет нормаль плоскости глаза.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        inner_corner_idx: Индекс внутреннего угла глаза.
        outer_corner_idx: Индекс внешнего угла глаза.
        upper_lid_idx: Индекс верхней точки века.

    Возвращает:
        np.ndarray: Нормаль к плоскости глаза (единичный вектор).
    """
    inner_corner = landmarks.landmark[inner_corner_idx]
    outer_corner = landmarks.landmark[outer_corner_idx]
    upper_lid = landmarks.landmark[upper_lid_idx]

    p1 = np.array([inner_corner.x, inner_corner.y, inner_corner.z])
    p2 = np.array([outer_corner.x, outer_corner.y, outer_corner.z])
    p3 = np.array([upper_lid.x, upper_lid.y, upper_lid.z])

    return compute_plane_normal(p1, p2, p3)


def compute_eyeball_center_3d(
    landmarks: any,
    inner_corner_idx: int,
    outer_corner_idx: int,
    upper_lid_idx: Optional[int] = None,
    eye_name: str = "Глаз"
) -> Tuple[float, float, float]:
    """
    Вычисляет центр глазного яблока (eyeball center) в 3D пространстве.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        inner_corner_idx: Индекс внутреннего угла глаза.
        outer_corner_idx: Индекс внешнего угла глаза.
        upper_lid_idx: Индекс верхней точки века (опционально).
        eye_name: Название глаза для отладки.

    Возвращает:
        Tuple[float, float, float]: 3D координаты центра глазного яблока (x, y, z).
    """
    # Получаем углы глаза в 3D
    inner_corner = landmarks.landmark[inner_corner_idx]
    outer_corner = landmarks.landmark[outer_corner_idx]

    inner_3d = np.array([inner_corner.x, inner_corner.y, inner_corner.z])
    outer_3d = np.array([outer_corner.x, outer_corner.y, outer_corner.z])

    # Вычисляем середину глазной щели
    eye_midpoint = (inner_3d + outer_3d) / 2.0

    # Используем нормаль плоскости через верхнюю точку века
    normal = compute_eye_plane_normal(
        landmarks, inner_corner_idx, outer_corner_idx, upper_lid_idx
    )
    
    # Смещение внутрь глаза (в направлении нормали к плоскости глаза)
    depth_offset = constants.EYEBALL_RADIUS * constants.DEPTH_OFFSET_FACTOR
    
    # Убеждаемся, что смещение направлено внутрь глаза (к камере, уменьшая Z)
    # В MediaPipe Z увеличивается при удалении от камеры
    # Смещение должно быть внутрь глаза (уменьшать Z, т.е. отрицательный Z)
    test_offset = -normal * depth_offset
    
    # Если Z-компонента положительная, значит смещение идет от камеры, нужно инвертировать нормаль
    if test_offset[2] > 0:
        normal = -normal
        offset_vector = -normal * depth_offset
    else:
        offset_vector = test_offset

    # Выводим нужные значения
    print(f"\n=== {eye_name.upper()} ===")
    print(f"eye_midpoint: x={eye_midpoint[0]:.6f}, y={eye_midpoint[1]:.6f}, z={eye_midpoint[2]:.6f}")
    print(f"eye_width: {constants.EYE_WIDTH:.6f}")
    print(f"eyeball_radius: {constants.EYEBALL_RADIUS:.6f}")
    print(f"offset_vector: x={offset_vector[0]:.6f}, y={offset_vector[1]:.6f}, z={offset_vector[2]:.6f}")
    print("=" * 60)

    # Центр глазного яблока
    eyeball_center = eye_midpoint + offset_vector

    return (float(eyeball_center[0]), float(eyeball_center[1]), float(eyeball_center[2]))


def compute_gaze_vector_3d(
    eyeball_center_3d: Tuple[float, float, float],
    iris_center_3d: Tuple[float, float, float],
    head_rotation_matrix: np.ndarray
) -> np.ndarray:
    """
    Вычисляет вектор направления взгляда в 3D пространстве.

    Параметры:
        eyeball_center_3d: Центр глазного яблока в 3D.
        iris_center_3d: Центр зрачка в 3D.
        head_rotation_matrix: Матрица поворота головы.

    Возвращает:
        np.ndarray: Вектор направления взгляда в мировой системе координат.
    """
    eyeball = np.array(eyeball_center_3d)
    iris = np.array(iris_center_3d)

    # Вычисляем локальный вектор взгляда (в системе координат глаза)
    gaze_local = iris - eyeball

    # Нормализуем
    norm = np.linalg.norm(gaze_local)
    if norm > 0:
        gaze_local = gaze_local / norm

    # Преобразуем в мировую систему координат через матрицу поворота головы
    gaze_world = head_rotation_matrix @ gaze_local

    return gaze_world
