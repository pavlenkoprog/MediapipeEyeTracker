"""
Тестовый скрипт для проверки метода compute_eyeball_center_3d.

Загружает изображение test_frame.jpg, обрабатывает его через MediaPipe
и выводит координаты центра глаз и разницу с углами глаз.
"""

import cv2
import numpy as np
import mediapipe as mp
import sys
import os

# Добавляем корневую директорию проекта в путь
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import constants
import eye_calculations
import visualization
import landmarks
from geometry import project_3d_to_2d, rotation_matrix_to_euler
from head_pose import HeadPoseEstimator


def get_corner_coordinates(landmarks, inner_corner_idx: int, outer_corner_idx: int) -> tuple:
    """
    Получает 3D координаты углов глаза.

    Параметры:
        landmarks: Объект landmarks из MediaPipe.
        inner_corner_idx: Индекс внутреннего угла глаза.
        outer_corner_idx: Индекс внешнего угла глаза.

    Возвращает:
        tuple: ((inner_x, inner_y, inner_z), (outer_x, outer_y, outer_z))
    """
    inner_corner = landmarks.landmark[inner_corner_idx]
    outer_corner = landmarks.landmark[outer_corner_idx]

    inner_3d = (inner_corner.x, inner_corner.y, inner_corner.z)
    outer_3d = (outer_corner.x, outer_corner.y, outer_corner.z)

    return inner_3d, outer_3d


def test_eyeball_center(image_path: str = None) -> None:
    """
    Тестирует метод compute_eyeball_center_3d на изображении.

    Параметры:
        image_path: Путь к изображению для тестирования.
    """
    # Определяем путь к файлу (в папке dev)
    if image_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        image_path = os.path.join(script_dir, "test_frame.jpg")
    
    # Проверяем существование файла
    if not os.path.exists(image_path):
        print(f"Ошибка: файл {image_path} не найден")
        print("Сначала запустите capture_frame.py для создания тестового кадра")
        return

    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        return

    # Инициализируем MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    # Инициализируем Head Pose Estimator
    head_pose_estimator = HeadPoseEstimator()

    # Конвертируем в RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        print("Ошибка: лицо не обнаружено на изображении")
        return

    face_landmarks = results.multi_face_landmarks[0]

    print("=" * 60)
    print("ТЕСТИРОВАНИЕ compute_eyeball_center_3d")
    print("=" * 60)

    # ЛЕВЫЙ ГЛАЗ
    print("\n--- ЛЕВЫЙ ГЛАЗ ---")
    left_center_3d, left_radius, left_points = eye_calculations.compute_eyeball_center_3d(
        face_landmarks,
        constants.LEFT_EYE_INDICES,
        "ЛЕВЫЙ ГЛАЗ"
    )
    print(f"Центр глазного яблока (center_3d): x={left_center_3d[0]:.6f}, y={left_center_3d[1]:.6f}, z={left_center_3d[2]:.6f}")
    print(f"Радиус: {left_radius:.6f}")

    # Получаем координаты углов левого глаза
    left_inner, left_outer = get_corner_coordinates(
        face_landmarks,
        constants.LEFT_EYE_INNER_CORNER,
        constants.LEFT_EYE_OUTER_CORNER
    )
    print(f"Внутренний угол (inner_corner): x={left_inner[0]:.6f}, y={left_inner[1]:.6f}, z={left_inner[2]:.6f}")
    print(f"Внешний угол (outer_corner): x={left_outer[0]:.6f}, y={left_outer[1]:.6f}, z={left_outer[2]:.6f}")

    # Вычисляем разницу
    left_diff_inner = (
        left_center_3d[0] - left_inner[0],
        left_center_3d[1] - left_inner[1],
        left_center_3d[2] - left_inner[2]
    )
    left_diff_outer = (
        left_center_3d[0] - left_outer[0],
        left_center_3d[1] - left_outer[1],
        left_center_3d[2] - left_outer[2]
    )

    print(f"\nРазница center_3d - inner_corner: dx={left_diff_inner[0]:.6f}, dy={left_diff_inner[1]:.6f}, dz={left_diff_inner[2]:.6f}")
    print(f"Разница center_3d - outer_corner: dx={left_diff_outer[0]:.6f}, dy={left_diff_outer[1]:.6f}, dz={left_diff_outer[2]:.6f}")

    # ПРАВЫЙ ГЛАЗ
    print("\n--- ПРАВЫЙ ГЛАЗ ---")
    right_center_3d, right_radius, right_points = eye_calculations.compute_eyeball_center_3d(
        face_landmarks,
        constants.RIGHT_EYE_INDICES,
        "ПРАВЫЙ ГЛАЗ"
    )
    print(f"Центр глазного яблока (center_3d): x={right_center_3d[0]:.6f}, y={right_center_3d[1]:.6f}, z={right_center_3d[2]:.6f}")
    print(f"Радиус: {right_radius:.6f}")

    # Получаем координаты углов правого глаза
    right_inner, right_outer = get_corner_coordinates(
        face_landmarks,
        constants.RIGHT_EYE_INNER_CORNER,
        constants.RIGHT_EYE_OUTER_CORNER
    )
    print(f"Внутренний угол (inner_corner): x={right_inner[0]:.6f}, y={right_inner[1]:.6f}, z={right_inner[2]:.6f}")
    print(f"Внешний угол (outer_corner): x={right_outer[0]:.6f}, y={right_outer[1]:.6f}, z={right_outer[2]:.6f}")

    # Вычисляем разницу
    right_diff_inner = (
        right_center_3d[0] - right_inner[0],
        right_center_3d[1] - right_inner[1],
        right_center_3d[2] - right_inner[2]
    )
    right_diff_outer = (
        right_center_3d[0] - right_outer[0],
        right_center_3d[1] - right_outer[1],
        right_center_3d[2] - right_outer[2]
    )

    print(f"\nРазница center_3d - inner_corner: dx={right_diff_inner[0]:.6f}, dy={right_diff_inner[1]:.6f}, dz={right_diff_inner[2]:.6f}")
    print(f"Разница center_3d - outer_corner: dx={right_diff_outer[0]:.6f}, dy={right_diff_outer[1]:.6f}, dz={right_diff_outer[2]:.6f}")

    # Оцениваем позу головы
    print("\n--- ПОЗА ГОЛОВЫ ---")
    rotation_vector, translation_vector, rotation_matrix = head_pose_estimator.estimate_head_pose(
        face_landmarks, image.shape
    )
    
    # Преобразуем в углы Эйлера
    yaw, pitch, roll = rotation_matrix_to_euler(rotation_matrix)
    
    print(f"Yaw (поворот влево/вправо): {yaw:.2f}°")
    if yaw > 0:
        print(f"  → Голова повернута ВПРАВО на {abs(yaw):.2f}°")
    elif yaw < 0:
        print(f"  → Голова повернута ВЛЕВО на {abs(yaw):.2f}°")
    else:
        print(f"  → Голова смотрит прямо")
    
    print(f"Pitch (наклон вверх/вниз): {pitch:.2f}°")
    if pitch > 0:
        print(f"  → Голова наклонена ВНИЗ на {abs(pitch):.2f}°")
    elif pitch < 0:
        print(f"  → Голова наклонена ВВЕРХ на {abs(pitch):.2f}°")
    else:
        print(f"  → Голова в горизонтальном положении")
    
    print(f"Roll (наклон влево/вправо): {roll:.2f}°")
    if roll > 0:
        print(f"  → Голова наклонена ВПРАВО на {abs(roll):.2f}°")
    elif roll < 0:
        print(f"  → Голова наклонена ВЛЕВО на {abs(roll):.2f}°")
    else:
        print(f"  → Голова не наклонена")
    
    # Исправляем индексацию для векторов (могут быть разной формы)
    rv_0 = float(rotation_vector[0]) if rotation_vector.ndim == 1 else float(rotation_vector[0][0])
    rv_1 = float(rotation_vector[1]) if rotation_vector.ndim == 1 else float(rotation_vector[1][0])
    rv_2 = float(rotation_vector[2]) if rotation_vector.ndim == 1 else float(rotation_vector[2][0])
    
    tv_0 = float(translation_vector[0]) if translation_vector.ndim == 1 else float(translation_vector[0][0])
    tv_1 = float(translation_vector[1]) if translation_vector.ndim == 1 else float(translation_vector[1][0])
    tv_2 = float(translation_vector[2]) if translation_vector.ndim == 1 else float(translation_vector[2][0])
    
    print(f"\nВектор поворота (rotation_vector): [{rv_0:.4f}, {rv_1:.4f}, {rv_2:.4f}]")
    print(f"Вектор смещения (translation_vector): [{tv_0:.2f}, {tv_1:.2f}, {tv_2:.2f}] мм")
    
    print("\nМатрица поворота:")
    print(f"  [{float(rotation_matrix[0,0]):.4f}, {float(rotation_matrix[0,1]):.4f}, {float(rotation_matrix[0,2]):.4f}]")
    print(f"  [{float(rotation_matrix[1,0]):.4f}, {float(rotation_matrix[1,1]):.4f}, {float(rotation_matrix[1,2]):.4f}]")
    print(f"  [{float(rotation_matrix[2,0]):.4f}, {float(rotation_matrix[2,1]):.4f}, {float(rotation_matrix[2,2]):.4f}]")

    # Вычисляем выровненные координаты center_3d (если голова смотрит идеально ровно)
    print("\n--- ВЫРОВНЕННЫЕ КООРДИНАТЫ (голова смотрит идеально ровно) ---")
    
    # rotation_matrix поворачивает из системы модели в систему камеры
    # Чтобы выровнять голову, применяем обратную матрицу (транспонированную для ортогональной)
    rotation_matrix_inv = rotation_matrix.T
    
    # Преобразуем center_3d в numpy массивы
    left_center_3d_array = np.array(left_center_3d)
    right_center_3d_array = np.array(right_center_3d)
    
    # Преобразуем outer_corner в numpy массивы
    left_outer_array = np.array(left_outer)
    right_outer_array = np.array(right_outer)
    
    # НАБОР 1: center_3d относительно outer_corner = [0,0,0] и без поворота головы
    # Сначала выравниваем голову (убираем поворот) для обеих точек
    left_center_aligned = rotation_matrix_inv @ left_center_3d_array
    left_outer_aligned = rotation_matrix_inv @ left_outer_array
    right_center_aligned = rotation_matrix_inv @ right_center_3d_array
    right_outer_aligned = rotation_matrix_inv @ right_outer_array
    
    # Затем смещаем координаты так, чтобы outer_corner был в [0,0,0]
    left_center_3d_set1 = left_center_aligned - left_outer_aligned
    right_center_3d_set1 = right_center_aligned - right_outer_aligned
    
    # НАБОР 2: center_3d без поворота головы (outer_corner остается как есть)
    left_center_3d_set2 = left_center_aligned
    right_center_3d_set2 = right_center_aligned
    
    print(f"\nНАБОР 1: center_3d при outer_corner=[0,0,0] и без поворота головы")
    print(f"ЛЕВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={left_center_3d_set1[0]:.6f}, y={left_center_3d_set1[1]:.6f}, z={left_center_3d_set1[2]:.6f}")
    print(f"ПРАВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={right_center_3d_set1[0]:.6f}, y={right_center_3d_set1[1]:.6f}, z={right_center_3d_set1[2]:.6f}")
    
    print(f"\nНАБОР 2: center_3d без поворота головы (outer_corner остается как есть)")
    print(f"ЛЕВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={left_center_3d_set2[0]:.6f}, y={left_center_3d_set2[1]:.6f}, z={left_center_3d_set2[2]:.6f}")
    print(f"ПРАВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={right_center_3d_set2[0]:.6f}, y={right_center_3d_set2[1]:.6f}, z={right_center_3d_set2[2]:.6f}")
    
    print(f"\nДля справки - текущие координаты:")
    print(f"ЛЕВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={left_center_3d[0]:.6f}, y={left_center_3d[1]:.6f}, z={left_center_3d[2]:.6f}")
    print(f"  outer_corner: x={left_outer[0]:.6f}, y={left_outer[1]:.6f}, z={left_outer[2]:.6f}")
    print(f"  Разница (center - outer): dx={left_center_3d[0] - left_outer[0]:.6f}, dy={left_center_3d[1] - left_outer[1]:.6f}, dz={left_center_3d[2] - left_outer[2]:.6f}")
    print(f"ПРАВЫЙ ГЛАЗ:")
    print(f"  center_3d: x={right_center_3d[0]:.6f}, y={right_center_3d[1]:.6f}, z={right_center_3d[2]:.6f}")
    print(f"  outer_corner: x={right_outer[0]:.6f}, y={right_outer[1]:.6f}, z={right_outer[2]:.6f}")
    print(f"  Разница (center - outer): dx={right_center_3d[0] - right_outer[0]:.6f}, dy={right_center_3d[1] - right_outer[1]:.6f}, dz={right_center_3d[2] - right_outer[2]:.6f}")
    
    print(f"\nПроверка НАБОР 1 (должна быть близка к разнице выше, но в выровненной системе):")
    print(f"ЛЕВЫЙ ГЛАЗ - разница в выровненной системе: dx={left_center_3d_set1[0]:.6f}, dy={left_center_3d_set1[1]:.6f}, dz={left_center_3d_set1[2]:.6f}")
    print(f"ПРАВЫЙ ГЛАЗ - разница в выровненной системе: dx={right_center_3d_set1[0]:.6f}, dy={right_center_3d_set1[1]:.6f}, dz={right_center_3d_set1[2]:.6f}")

    print("\n" + "=" * 60)

    # Получаем точки глаз и зрачков для визуализации
    left_eye, right_eye, left_iris, right_iris = landmarks.get_eye_points(
        face_landmarks, image.shape
    )

    # Получаем точки зрачков в 2D для отрисовки
    left_iris_points_2d = []
    for idx in constants.LEFT_IRIS_INDICES:
        landmark = face_landmarks.landmark[idx]
        point_2d = project_3d_to_2d((landmark.x, landmark.y, landmark.z), image.shape)
        left_iris_points_2d.append(point_2d)
    
    right_iris_points_2d = []
    for idx in constants.RIGHT_IRIS_INDICES:
        landmark = face_landmarks.landmark[idx]
        point_2d = project_3d_to_2d((landmark.x, landmark.y, landmark.z), image.shape)
        right_iris_points_2d.append(point_2d)

    # Получаем ключевые точки глаза в 2D для отрисовки
    left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d = visualization.get_eye_key_points_2d(
        face_landmarks, image.shape,
        constants.LEFT_EYE_INNER_CORNER, constants.LEFT_EYE_OUTER_CORNER, constants.LEFT_UPPER_LID_IDX
    )
    right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d = visualization.get_eye_key_points_2d(
        face_landmarks, image.shape,
        constants.RIGHT_EYE_INNER_CORNER, constants.RIGHT_EYE_OUTER_CORNER, constants.RIGHT_UPPER_LID_IDX
    )

    # Вычисляем центры зрачков в 3D
    left_iris_center_3d = eye_calculations.get_iris_center_3d(
        face_landmarks, constants.LEFT_IRIS_INDICES
    )
    right_iris_center_3d = eye_calculations.get_iris_center_3d(
        face_landmarks, constants.RIGHT_IRIS_INDICES
    )

    # Проецируем центры зрачков на 2D
    left_iris_center_2d = project_3d_to_2d(left_iris_center_3d, image.shape)
    right_iris_center_2d = project_3d_to_2d(right_iris_center_3d, image.shape)

    # Проецируем центры глазных яблок на 2D
    left_eyeball_center_2d = project_3d_to_2d(left_center_3d, image.shape)
    right_eyeball_center_2d = project_3d_to_2d(right_center_3d, image.shape)

    # Вычисляем локальные векторы взгляда
    left_gaze_local_raw = np.array(left_iris_center_3d) - np.array(left_center_3d)
    left_gaze_local_norm = np.linalg.norm(left_gaze_local_raw)
    if left_gaze_local_norm > 0:
        left_gaze_local = left_gaze_local_raw / left_gaze_local_norm
    else:
        left_gaze_local = None

    right_gaze_local_raw = np.array(right_iris_center_3d) - np.array(right_center_3d)
    right_gaze_local_norm = np.linalg.norm(right_gaze_local_raw)
    if right_gaze_local_norm > 0:
        right_gaze_local = right_gaze_local_raw / right_gaze_local_norm
    else:
        right_gaze_local = None

    # Усредняем локальные направления взгляда
    if left_gaze_local is not None and right_gaze_local is not None:
        avg_gaze_local = (left_gaze_local + right_gaze_local) / 2.0
        avg_gaze_local_norm = np.linalg.norm(avg_gaze_local)
        if avg_gaze_local_norm > 0:
            avg_gaze_local = avg_gaze_local / avg_gaze_local_norm
    else:
        avg_gaze_local = None

    # Создаем копию изображения для визуализации
    vis_image = image.copy()

    # Отрисовываем все элементы визуализации
    vis_image = visualization.draw_eye_points(
        vis_image,
        left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d,
        right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d,
        left_iris_center=left_iris_center_2d,
        right_iris_center=right_iris_center_2d,
        left_eyeball_center=left_eyeball_center_2d,
        right_eyeball_center=right_eyeball_center_2d,
        left_eyeball_radius=left_radius,
        right_eyeball_radius=right_radius,
        left_eyeball_center_3d=left_center_3d,
        right_eyeball_center_3d=right_center_3d,
        left_sphere_points=left_points,
        right_sphere_points=right_points,
        left_iris_points_2d=left_iris_points_2d,
        right_iris_points_2d=right_iris_points_2d,
        image_shape=image.shape,
        left_gaze_local=left_gaze_local,
        right_gaze_local=right_gaze_local,
        avg_gaze_local=avg_gaze_local
    )

    # Показываем изображение
    cv2.imshow("Test Eyeball Center - Press any key to close", vis_image)
    print("\nНажмите любую клавишу в окне изображения для закрытия...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    face_mesh.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Тестирование compute_eyeball_center_3d")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Путь к изображению для тестирования (по умолчанию: dev/test_frame.jpg)"
    )
    args = parser.parse_args()

    test_eyeball_center(args.image)

