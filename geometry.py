"""
Геометрические утилиты для работы с 3D координатами и трансформациями.
"""

import numpy as np
from typing import Tuple, List


def rotation_matrix_to_euler(rotation_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Преобразует матрицу поворота в углы Эйлера (yaw, pitch, roll).

    Параметры:
        rotation_matrix: Матрица поворота 3x3.

    Возвращает:
        Tuple[float, float, float]: (yaw, pitch, roll) в градусах.
    """
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)

    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = np.arctan2(-rotation_matrix[2, 0], sy)
        z = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        x = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        y = np.arctan2(-rotation_matrix[2, 0], sy)
        z = 0

    # Конвертируем в градусы
    pitch = np.degrees(x)
    yaw = np.degrees(y)
    roll = np.degrees(z)

    return yaw, pitch, roll


def project_3d_to_2d(
    point_3d: Tuple[float, float, float],
    image_shape: Tuple[int, int]
) -> Tuple[int, int]:
    """
    Проецирует 3D точку на 2D изображение.

    Параметры:
        point_3d: 3D координаты точки (x, y, z) в нормализованных координатах [0, 1].
        image_shape: Размеры изображения (высота, ширина).

    Возвращает:
        Tuple[int, int]: 2D координаты точки на изображении.
    """
    height, width = image_shape[:2]
    x, y, _ = point_3d

    pixel_x = int(x * width)
    pixel_y = int(y * height)

    return (pixel_x, pixel_y)


def compute_plane_normal(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray
) -> np.ndarray:
    """
    Вычисляет нормаль плоскости по трем точкам.

    Параметры:
        p1: Первая точка плоскости.
        p2: Вторая точка плоскости.
        p3: Третья точка плоскости.

    Возвращает:
        np.ndarray: Нормаль к плоскости (единичный вектор).
    """
    # Вычисляем нормаль через векторное произведение
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    
    # Нормализуем
    norm = np.linalg.norm(normal)
    if norm > 0:
        normal = normal / norm

    return normal


def compute_sphere_center_from_points(points: List[np.ndarray]) -> np.ndarray:
    """
    Вычисляет центр сферы, проходящей через точки (метод наименьших квадратов).

    Параметры:
        points: Список точек (минимум 4 точки для однозначного определения).

    Возвращает:
        np.ndarray: Центр сферы.
    """
    points_array = np.array(points)
    
    # Уравнение сферы: (x - cx)^2 + (y - cy)^2 + (z - cz)^2 = r^2
    # Раскрываем: x^2 + y^2 + z^2 - 2*x*cx - 2*y*cy - 2*z*cz + (cx^2 + cy^2 + cz^2 - r^2) = 0
    # Линеаризуем: x^2 + y^2 + z^2 = 2*x*cx + 2*y*cy + 2*z*cz + c
    
    x = points_array[:, 0]
    y = points_array[:, 1]
    z = points_array[:, 2]
    
    # Строим систему уравнений
    A = np.column_stack([2 * x, 2 * y, 2 * z, np.ones(len(points))])
    b = x**2 + y**2 + z**2
    
    # Решаем методом наименьших квадратов
    result = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy, cz, c = result
    
    return np.array([cx, cy, cz])