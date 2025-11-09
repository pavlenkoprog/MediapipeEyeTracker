"""
Упрощенный метод определения центра глазного яблока с использованием векторов смещения.

Использует фиксированные векторы смещения от outer_corner, повернутые по матрице поворота головы.
"""

import cv2
import numpy as np
import mediapipe as mp
import sys
import os

# Добавляем корневую директорию проекта в путь
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Добавляем папку dev в путь для импорта head_pose_calculator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import constants
import eye_calculations
import visualization
import landmarks
from geometry import project_3d_to_2d
from head_pose_calculator import HeadPoseCalculator

# Фиксированные векторы смещения (из visualize_3d_points.py)
# Это смещение center_3d относительно outer_corner в выровненной системе координат
LEFT_EYE_OFFSET = np.array([0.03, 0.01, 0.0])  # Левый глаз
RIGHT_EYE_OFFSET = np.array([-0.03, 0.01, 0.0])  # Правый глаз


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


def euler_to_rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """
    Преобразует углы Эйлера (yaw, pitch, roll) в матрицу поворота.

    Параметры:
        yaw: Угол поворота вокруг оси Z (в градусах).
        pitch: Угол поворота вокруг оси Y (в градусах).
        roll: Угол поворота вокруг оси X (в градусах).

    Возвращает:
        np.ndarray: Матрица поворота 3x3.
    """
    # Конвертируем в радианы
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    roll_rad = np.radians(roll)

    # Матрицы поворота вокруг каждой оси
    cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_p, sin_p = np.cos(pitch_rad), np.sin(pitch_rad)
    cos_r, sin_r = np.cos(roll_rad), np.sin(roll_rad)

    # Поворот вокруг Z (yaw)
    Rz = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])

    # Поворот вокруг Y (pitch)
    Ry = np.array([
        [cos_p, 0, sin_p],
        [0, 1, 0],
        [-sin_p, 0, cos_p]
    ])

    # Поворот вокруг X (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, cos_r, -sin_r],
        [0, sin_r, cos_r]
    ])

    # Композиция поворотов: R = Rz * Ry * Rx
    rotation_matrix = Rz @ Ry @ Rx

    return rotation_matrix


def compute_eyeball_center_with_offset(
    outer_corner_3d: tuple,
    eye_offset: np.ndarray,
    rotation_matrix: np.ndarray
) -> tuple:
    """
    Вычисляет центр глазного яблока используя вектор смещения, повернутый по матрице поворота головы.

    Параметры:
        outer_corner_3d: 3D координаты внешнего угла глаза.
        eye_offset: Вектор смещения от outer_corner в выровненной системе координат.
        rotation_matrix: Матрица поворота головы.

    Возвращает:
        tuple: 3D координаты центра глазного яблока (x, y, z).
    """
    # Преобразуем offset из выровненной системы в текущую систему координат
    # rotation_matrix поворачивает из системы модели в систему камеры
    # Поэтому применяем rotation_matrix к offset
    offset_in_camera_space = rotation_matrix @ eye_offset
    
    # Добавляем повернутый offset к outer_corner
    outer_corner_array = np.array(outer_corner_3d)
    center_3d = outer_corner_array + offset_in_camera_space
    
    return (float(center_3d[0]), float(center_3d[1]), float(center_3d[2]))


def test_offset_method(image_path: str = None) -> None:
    """
    Тестирует метод определения центра глазного яблока с использованием векторов смещения.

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

    # Инициализируем Head Pose Calculator
    head_pose_calculator = HeadPoseCalculator()

    # Конвертируем в RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        print("Ошибка: лицо не обнаружено на изображении")
        return

    face_landmarks = results.multi_face_landmarks[0]

    print("=" * 60)
    print("ТЕСТИРОВАНИЕ МЕТОДА С ВЕКТОРАМИ СМЕЩЕНИЯ")
    print("=" * 60)

    # Получаем координаты углов глаз
    left_inner, left_outer = get_corner_coordinates(
        face_landmarks,
        constants.LEFT_EYE_INNER_CORNER,
        constants.LEFT_EYE_OUTER_CORNER
    )
    right_inner, right_outer = get_corner_coordinates(
        face_landmarks,
        constants.RIGHT_EYE_INNER_CORNER,
        constants.RIGHT_EYE_OUTER_CORNER
    )

    # Вычисляем углы наклона головы по outer_corner точкам
    yaw, pitch, roll = head_pose_calculator.calculate_head_pose_from_eye_corners(
        left_outer, right_outer
    )

    # Преобразуем углы Эйлера в матрицу поворота
    rotation_matrix = euler_to_rotation_matrix(yaw, pitch, roll)

    print("\n--- ПОЗА ГОЛОВЫ ---")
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

    print("\nМатрица поворота:")
    print(f"  [{float(rotation_matrix[0,0]):.4f}, {float(rotation_matrix[0,1]):.4f}, {float(rotation_matrix[0,2]):.4f}]")
    print(f"  [{float(rotation_matrix[1,0]):.4f}, {float(rotation_matrix[1,1]):.4f}, {float(rotation_matrix[1,2]):.4f}]")
    print(f"  [{float(rotation_matrix[2,0]):.4f}, {float(rotation_matrix[2,1]):.4f}, {float(rotation_matrix[2,2]):.4f}]")

    # Вычисляем center_3d методом с векторами смещения
    left_center_3d_offset = compute_eyeball_center_with_offset(
        left_outer,
        LEFT_EYE_OFFSET,
        rotation_matrix
    )
    right_center_3d_offset = compute_eyeball_center_with_offset(
        right_outer,
        RIGHT_EYE_OFFSET,
        rotation_matrix
    )

    # Вычисляем center_3d стандартным методом для сравнения
    left_center_3d_standard, left_radius, _ = eye_calculations.compute_eyeball_center_3d(
        face_landmarks,
        constants.LEFT_EYE_INDICES,
        "ЛЕВЫЙ ГЛАЗ"
    )
    right_center_3d_standard, right_radius, _ = eye_calculations.compute_eyeball_center_3d(
        face_landmarks,
        constants.RIGHT_EYE_INDICES,
        "ПРАВЫЙ ГЛАЗ"
    )

    print("\n--- ЛЕВЫЙ ГЛАЗ ---")
    print(f"outer_corner: x={left_outer[0]:.6f}, y={left_outer[1]:.6f}, z={left_outer[2]:.6f}")
    print(f"\nМетод с векторами смещения:")
    print(f"  center_3d: x={left_center_3d_offset[0]:.6f}, y={left_center_3d_offset[1]:.6f}, z={left_center_3d_offset[2]:.6f}")
    print(f"\nСтандартный метод (compute_eyeball_center_3d):")
    print(f"  center_3d: x={left_center_3d_standard[0]:.6f}, y={left_center_3d_standard[1]:.6f}, z={left_center_3d_standard[2]:.6f}")
    print(f"  radius: {left_radius:.6f}")
    
    # Вычисляем разницу
    diff_left = np.array(left_center_3d_offset) - np.array(left_center_3d_standard)
    print(f"\nРазница (offset - standard):")
    print(f"  dx={diff_left[0]:.6f}, dy={diff_left[1]:.6f}, dz={diff_left[2]:.6f}")
    print(f"  расстояние: {np.linalg.norm(diff_left):.6f}")

    print("\n--- ПРАВЫЙ ГЛАЗ ---")
    print(f"outer_corner: x={right_outer[0]:.6f}, y={right_outer[1]:.6f}, z={right_outer[2]:.6f}")
    print(f"\nМетод с векторами смещения:")
    print(f"  center_3d: x={right_center_3d_offset[0]:.6f}, y={right_center_3d_offset[1]:.6f}, z={right_center_3d_offset[2]:.6f}")
    print(f"\nСтандартный метод (compute_eyeball_center_3d):")
    print(f"  center_3d: x={right_center_3d_standard[0]:.6f}, y={right_center_3d_standard[1]:.6f}, z={right_center_3d_standard[2]:.6f}")
    print(f"  radius: {right_radius:.6f}")
    
    # Вычисляем разницу
    diff_right = np.array(right_center_3d_offset) - np.array(right_center_3d_standard)
    print(f"\nРазница (offset - standard):")
    print(f"  dx={diff_right[0]:.6f}, dy={diff_right[1]:.6f}, dz={diff_right[2]:.6f}")
    print(f"  расстояние: {np.linalg.norm(diff_right):.6f}")

    # Показываем повернутые векторы смещения
    left_offset_rotated = rotation_matrix @ LEFT_EYE_OFFSET
    right_offset_rotated = rotation_matrix @ RIGHT_EYE_OFFSET
    print(f"\n--- ПОВЕРНУТЫЕ ВЕКТОРЫ СМЕЩЕНИЯ ---")
    print(f"ЛЕВЫЙ ГЛАЗ:")
    print(f"  Исходный offset: [{LEFT_EYE_OFFSET[0]:.6f}, {LEFT_EYE_OFFSET[1]:.6f}, {LEFT_EYE_OFFSET[2]:.6f}]")
    print(f"  Повернутый offset: [{left_offset_rotated[0]:.6f}, {left_offset_rotated[1]:.6f}, {left_offset_rotated[2]:.6f}]")
    print(f"ПРАВЫЙ ГЛАЗ:")
    print(f"  Исходный offset: [{RIGHT_EYE_OFFSET[0]:.6f}, {RIGHT_EYE_OFFSET[1]:.6f}, {RIGHT_EYE_OFFSET[2]:.6f}]")
    print(f"  Повернутый offset: [{right_offset_rotated[0]:.6f}, {right_offset_rotated[1]:.6f}, {right_offset_rotated[2]:.6f}]")

    print("\n" + "=" * 60)

    # Визуализация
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

    # Проецируем центры глазных яблок на 2D (оба метода)
    left_eyeball_center_2d_offset = project_3d_to_2d(left_center_3d_offset, image.shape)
    right_eyeball_center_2d_offset = project_3d_to_2d(right_center_3d_offset, image.shape)
    left_eyeball_center_2d_standard = project_3d_to_2d(left_center_3d_standard, image.shape)
    right_eyeball_center_2d_standard = project_3d_to_2d(right_center_3d_standard, image.shape)

    # Вычисляем локальные векторы взгляда (используем offset метод)
    left_gaze_local_raw = np.array(left_iris_center_3d) - np.array(left_center_3d_offset)
    left_gaze_local_norm = np.linalg.norm(left_gaze_local_raw)
    if left_gaze_local_norm > 0:
        left_gaze_local = left_gaze_local_raw / left_gaze_local_norm
    else:
        left_gaze_local = None

    right_gaze_local_raw = np.array(right_iris_center_3d) - np.array(right_center_3d_offset)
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

    # Отрисовываем стандартную визуализацию
    vis_image = visualization.draw_eye_points(
        vis_image,
        left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d,
        right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d,
        left_iris_center=left_iris_center_2d,
        right_iris_center=right_iris_center_2d,
        left_eyeball_center=left_eyeball_center_2d_standard,
        right_eyeball_center=right_eyeball_center_2d_standard,
        left_eyeball_radius=left_radius,
        right_eyeball_radius=right_radius,
        left_eyeball_center_3d=left_center_3d_standard,
        right_eyeball_center_3d=right_center_3d_standard,
        left_sphere_points=None,
        right_sphere_points=None,
        left_iris_points_2d=left_iris_points_2d,
        right_iris_points_2d=right_iris_points_2d,
        image_shape=image.shape,
        left_gaze_local=left_gaze_local,
        right_gaze_local=right_gaze_local,
        avg_gaze_local=avg_gaze_local
    )

    # Отрисовываем центры метода с offset (зеленым цветом)
    cv2.circle(vis_image, left_eyeball_center_2d_offset, 5, (0, 255, 0), -1)  # Зеленый
    cv2.circle(vis_image, right_eyeball_center_2d_offset, 5, (0, 255, 0), -1)  # Зеленый
    
    # Линия от стандартного к offset методу
    cv2.line(vis_image, left_eyeball_center_2d_standard, left_eyeball_center_2d_offset, (0, 255, 0), 2)
    cv2.line(vis_image, right_eyeball_center_2d_standard, right_eyeball_center_2d_offset, (0, 255, 0), 2)

    # Подписи
    cv2.putText(vis_image, "Standard (red)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(vis_image, "Offset Method (green)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Показываем изображение
    cv2.imshow("Offset Method Comparison - Press any key to close", vis_image)
    print("\nНажмите любую клавишу в окне изображения для закрытия...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    face_mesh.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Тестирование метода определения центра глазного яблока с векторами смещения")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Путь к изображению для тестирования (по умолчанию: dev/test_frame.jpg)"
    )
    args = parser.parse_args()

    test_offset_method(args.image)

