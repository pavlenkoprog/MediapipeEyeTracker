"""
Класс для вычисления углов наклона головы по двум точкам outer_corner.
"""

import numpy as np
import sys
import os
import  cv2
from typing import Tuple

# Добавляем корневую директорию проекта в путь
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import constants


class HeadPoseCalculator:
    """
    Класс для вычисления углов наклона головы по двум точкам outer_corner.
    """

    def __init__(self) -> None:
        """
        Инициализирует класс.
        """
        pass

    def _normalize_angle(self, angle: float, max_angle: float = 180) -> float:
        """
        Нормализует угол в диапазон [-max_angle, max_angle].

        Параметры:
            angle: Угол в градусах.
            max_angle: Максимальное значение угла.

        Возвращает:
            float: Нормализованный угол.
        """
        while angle > max_angle:
            angle -= 360
        while angle < -max_angle:
            angle += 360
        return angle

    def calculate_head_pose_from_eye_corners(
        self,
        left_outer_corner_3d: Tuple[float, float, float],
        right_outer_corner_3d: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        """
        Вычисляет углы наклона головы по двум точкам outer_corner.

        Если голова не повернута, точки должны быть на одной высоте (y) и одной глубине (z).
        Угол наклона головы вычисляется как угол наклона вектора между этими двумя точками.

        Параметры:
            left_outer_corner_3d: 3D координаты левого outer_corner (x, y, z).
            right_outer_corner_3d: 3D координаты правого outer_corner (x, y, z).

        Возвращает:
            Tuple[float, float, float]: (yaw, pitch, roll) в градусах.
        """
        left_point = np.array(left_outer_corner_3d)
        right_point = np.array(right_outer_corner_3d)
        
        # Вектор от левого к правому глазу
        eye_vector = right_point - left_point
        
        # Нормализуем вектор
        eye_vector_norm = np.linalg.norm(eye_vector)
        if eye_vector_norm < 1e-6:
            return (0.0, 0.0, 0.0)
        
        eye_vector_normalized = eye_vector / eye_vector_norm
        
        # Yaw (поворот влево/вправо) - угол проекции на плоскость XZ
        # Если голова не повернута, вектор должен быть параллелен оси X
        yaw = np.degrees(np.arctan2(eye_vector_normalized[2], eye_vector_normalized[0]))
        
        # Pitch (наклон вверх/вниз) - угол проекции на плоскость YZ
        # Если голова не наклонена, y компонента должна быть 0
        pitch = np.degrees(np.arcsin(-eye_vector_normalized[1]))
        
        # Roll (наклон влево/вправо) - вычисляем по разнице высот точек
        # Если голова не наклонена, точки должны быть на одной высоте (y)
        height_diff = right_point[1] - left_point[1]
        # Расстояние между точками в плоскости XY
        horizontal_dist = np.sqrt((right_point[0] - left_point[0])**2 + (right_point[2] - left_point[2])**2)
        if horizontal_dist > 1e-6:
            roll = np.degrees(np.arctan2(height_diff, horizontal_dist))
        else:
            roll = 0.0
        
        # Нормализуем углы
        yaw = self._normalize_angle(yaw)
        pitch = self._normalize_angle(pitch, 90)
        roll = self._normalize_angle(roll, 90)
        
        return (yaw, pitch, roll)


if __name__ == "__main__":
    """
    Тестирование класса HeadPoseCalculator на обработанном кадре.
    """
    import mediapipe as mp
    from geometry import project_3d_to_2d

    # Определяем путь к файлу (в папке dev)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "test_frame.jpg")

    # Проверяем существование файла
    if not os.path.exists(image_path):
        print(f"Ошибка: файл {image_path} не найден")
        print("Сначала запустите capture_frame.py для создания тестового кадра")
        exit(1)

    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        exit(1)

    # Инициализируем MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    # Конвертируем в RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        print("Ошибка: лицо не обнаружено на изображении")
        exit(1)

    face_landmarks = results.multi_face_landmarks[0]
    height, width = image.shape[:2]

    # Получаем 3D координаты outer_corner
    left_outer_landmark = face_landmarks.landmark[constants.LEFT_EYE_OUTER_CORNER]
    right_outer_landmark = face_landmarks.landmark[constants.RIGHT_EYE_OUTER_CORNER]
    
    left_outer_3d = (left_outer_landmark.x, left_outer_landmark.y, left_outer_landmark.z)
    right_outer_3d = (right_outer_landmark.x, right_outer_landmark.y, right_outer_landmark.z)

    # Создаем экземпляр класса
    calculator = HeadPoseCalculator()

    # Вычисляем углы по outer_corner
    yaw, pitch, roll = calculator.calculate_head_pose_from_eye_corners(
        left_outer_3d, right_outer_3d
    )

    # Выводим результаты
    print("=" * 60)
    print("РЕЗУЛЬТАТЫ ВЫЧИСЛЕНИЯ ПОЗЫ ГОЛОВЫ")
    print("=" * 60)

    print(f"\n--- УГЛЫ НАКЛОНА ГОЛОВЫ ---")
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
    
    print(f"\nКоординаты outer_corner:")
    print(f"  Левый: x={left_outer_3d[0]:.6f}, y={left_outer_3d[1]:.6f}, z={left_outer_3d[2]:.6f}")
    print(f"  Правый: x={right_outer_3d[0]:.6f}, y={right_outer_3d[1]:.6f}, z={right_outer_3d[2]:.6f}")
    print(f"  Разница по Y (высота): {right_outer_3d[1] - left_outer_3d[1]:.6f}")
    print(f"  Разница по Z (глубина): {right_outer_3d[2] - left_outer_3d[2]:.6f}")

    print("=" * 60)

    # Визуализация изображения с точками
    import cv2
    from geometry import project_3d_to_2d
    
    vis_image = image.copy()
    
    # Отрисовываем outer_corner точки
    left_outer_2d = project_3d_to_2d(left_outer_3d, image.shape)
    right_outer_2d = project_3d_to_2d(right_outer_3d, image.shape)
    
    cv2.circle(vis_image, left_outer_2d, 3, (255, 255, 0), -1)  # Желтый круг
    cv2.circle(vis_image, right_outer_2d, 3, (255, 255, 0), -1)  # Желтый круг
    
    # Линия между точками
    cv2.line(vis_image, left_outer_2d, right_outer_2d, (0, 255, 255), 1)
    
    # Показываем изображение
    cv2.imshow("Head Pose Points - Press any key to close", vis_image)
    print("\nНажмите любую клавишу в окне изображения для закрытия...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    face_mesh.close()

