"""
Вычисления, связанные с глазами: центры зрачков, центры глазных яблок, векторы взгляда.
"""

import numpy as np
from typing import Tuple, List
import constants
from geometry import compute_plane_normal, compute_sphere_center_from_points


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
    eye_indices: List[int],
    eye_name: str = "Глаз"
) -> Tuple[Tuple[float, float, float], float, List[np.ndarray]]:
    """
    Вычисляет центр и радиус глазного яблока (eyeball center) в 3D пространстве.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        eye_indices: Список индексов точек глаза для построения сферы.
        eye_name: Название глаза для отладки.

    Возвращает:
        Tuple[Tuple[float, float, float], float, List[np.ndarray]]: 
            ((x, y, z) - 3D координаты центра глазного яблока, радиус, список точек).
    """
    # Получаем точки глаза в 3D
    points = []
    for idx in eye_indices:
        landmark = landmarks.landmark[idx]
        point = np.array([landmark.x, landmark.y, landmark.z])
        points.append(point)
    
    # Вычисляем центр сферы методом наименьших квадратов
    eyeball_center = compute_sphere_center_from_points(points)
    
    # Вычисляем радиус как среднее расстояние от центра до точек
    distances = [np.linalg.norm(eyeball_center - point) for point in points]
    eyeball_radius = np.mean(distances)
    
    # Если радиус превышает максимальный, пересчитываем центр с учетом ограничения
    if eyeball_radius > constants.MAX_EYEBALL_RADIUS:
        # Используем фиксированный радиус и пересчитываем центр
        # Минимизируем сумму квадратов отклонений при фиксированном радиусе
        eyeball_radius = constants.MAX_EYEBALL_RADIUS
        
        # Пересчитываем центр так, чтобы минимизировать отклонения
        # Ищем центр, который минимизирует |center - point|^2 при условии |center - point| <= MAX_RADIUS
        # Используем итеративный подход: смещаем центр к точкам, которые слишком далеко
        max_iterations = 10
        for _ in range(max_iterations):
            distances = [np.linalg.norm(eyeball_center - point) for point in points]
            max_distance = max(distances)
            
            if max_distance <= constants.MAX_EYEBALL_RADIUS:
                break
            
            # Находим точку с максимальным расстоянием и смещаем центр к ней
            max_idx = distances.index(max_distance)
            direction = points[max_idx] - eyeball_center
            direction_norm = np.linalg.norm(direction)
            if direction_norm > 0:
                # Смещаем центр так, чтобы расстояние до самой дальней точки стало MAX_RADIUS
                shift = direction * (max_distance - constants.MAX_EYEBALL_RADIUS) / direction_norm
                eyeball_center = eyeball_center + shift * 0.5  # Частичное смещение для стабильности
        
        # Финальный расчет радиуса
        distances = [np.linalg.norm(eyeball_center - point) for point in points]
        eyeball_radius = np.mean(distances)
    
    # Выводим нужные значения
    print(f"\n=== {eye_name.upper()} ===")
    print(f"Количество точек для сферы: {len(points)}")
    print(f"eyeball_center: x={eyeball_center[0]:.6f}, y={eyeball_center[1]:.6f}, z={eyeball_center[2]:.6f}")
    print(f"eyeball_radius: {eyeball_radius:.6f}")
    print("=" * 60)

    center_3d = (float(eyeball_center[0]), float(eyeball_center[1]), float(eyeball_center[2]))
    return center_3d, float(eyeball_radius), points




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
