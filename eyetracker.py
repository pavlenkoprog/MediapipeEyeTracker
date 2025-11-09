"""
Основной класс для отслеживания глаз и зрачков с использованием MediaPipe Face Mesh.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional

import constants
import landmarks
import eye_calculations
import visualization
from geometry import project_3d_to_2d
import sys
import os

# Добавляем папку dev в путь для импорта head_pose_calculator
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dev'))
from head_pose_calculator import HeadPoseCalculator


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
    offset_in_camera_space = rotation_matrix @ eye_offset
    
    # Добавляем повернутый offset к outer_corner
    outer_corner_array = np.array(outer_corner_3d)
    center_3d = outer_corner_array + offset_in_camera_space
    
    return (float(center_3d[0]), float(center_3d[1]), float(center_3d[2]))


class EyeTracker:
    """
    Класс для отслеживания глаз и зрачков с использованием MediaPipe Face Mesh.
    """

    def __init__(self, minimal_mode: bool = True) -> None:
        """
        Инициализирует MediaPipe Face Mesh для отслеживания лица.

        Параметры:
            minimal_mode: Если True, отображается только крестик взгляда и инструкции (по умолчанию).
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Режим отображения: True = только крестик и инструкции, False = полная визуализация
        self.minimal_mode = minimal_mode

        # Инициализируем Head Pose Calculator
        self.head_pose_calculator = HeadPoseCalculator()

        # Фиксированные векторы смещения для определения центра глазного яблока
        self.left_eye_offset = np.array([0.03, 0.01, 0.0])  # Левый глаз
        self.right_eye_offset = np.array([-0.03, 0.01, 0.0])  # Правый глаз

        # Временные переменные для сохранения данных между кадрами
        self._last_gaze_local = None
        self._last_left_gaze_local = None
        self._last_right_gaze_local = None
        self._last_avg_gaze_local = None

    def process_frame(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Обрабатывает один кадр изображения.

        Параметры:
            image: Входное изображение (BGR формат).

        Возвращает:
            np.ndarray | None: Обработанное изображение или None при отсутствии лица.
        """
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        left_eye, right_eye, left_iris, right_iris = landmarks.get_eye_points(
            face_landmarks, image.shape
        )

        # Получаем координаты outer_corner для обоих глаз
        left_outer_landmark = face_landmarks.landmark[constants.LEFT_EYE_OUTER_CORNER]
        right_outer_landmark = face_landmarks.landmark[constants.RIGHT_EYE_OUTER_CORNER]
        left_outer_3d = (left_outer_landmark.x, left_outer_landmark.y, left_outer_landmark.z)
        right_outer_3d = (right_outer_landmark.x, right_outer_landmark.y, right_outer_landmark.z)

        # Вычисляем углы наклона головы по outer_corner точкам
        yaw, pitch, roll = self.head_pose_calculator.calculate_head_pose_from_eye_corners(
            left_outer_3d, right_outer_3d
        )

        # Преобразуем углы Эйлера в матрицу поворота
        rotation_matrix = euler_to_rotation_matrix(yaw, pitch, roll)

        # Вычисляем центры глазных яблок в 3D используя новый метод с векторами смещения
        left_eyeball_center_3d = compute_eyeball_center_with_offset(
            left_outer_3d,
            self.left_eye_offset,
            rotation_matrix
        )
        right_eyeball_center_3d = compute_eyeball_center_with_offset(
            right_outer_3d,
            self.right_eye_offset,
            rotation_matrix
        )

        # Используем фиксированный радиус для визуализации (приблизительное значение)
        left_eyeball_radius_3d = 0.05
        right_eyeball_radius_3d = 0.05
        left_sphere_points = None
        right_sphere_points = None

        # Вычисляем центры зрачков в 3D
        left_iris_center_3d = eye_calculations.get_iris_center_3d(
            face_landmarks, constants.LEFT_IRIS_INDICES
        )
        right_iris_center_3d = eye_calculations.get_iris_center_3d(
            face_landmarks, constants.RIGHT_IRIS_INDICES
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

        # Шаг 3: Вычисляем локальные векторы направления взгляда (до преобразования)
        left_gaze_local_raw = np.array(left_iris_center_3d) - np.array(left_eyeball_center_3d)
        left_gaze_local_norm = np.linalg.norm(left_gaze_local_raw)
        if left_gaze_local_norm > 0:
            left_gaze_local_raw = left_gaze_local_raw / left_gaze_local_norm
        
        right_gaze_local_raw = np.array(right_iris_center_3d) - np.array(right_eyeball_center_3d)
        right_gaze_local_norm = np.linalg.norm(right_gaze_local_raw)
        if right_gaze_local_norm > 0:
            right_gaze_local_raw = right_gaze_local_raw / right_gaze_local_norm
        
        # Сглаживаем локальные векторы на 50% (экспоненциальное сглаживание)
        # smoothed = 0.5 * previous + 0.1 * current
        if self._last_left_gaze_local is not None:
            left_gaze_local = 0.3 * self._last_left_gaze_local + 0.1 * left_gaze_local_raw
            left_gaze_local_norm = np.linalg.norm(left_gaze_local)
            if left_gaze_local_norm > 0:
                left_gaze_local = left_gaze_local / left_gaze_local_norm
        else:
            left_gaze_local = left_gaze_local_raw
        
        if self._last_right_gaze_local is not None:
            right_gaze_local = 0.3 * self._last_right_gaze_local + 0.1 * right_gaze_local_raw
            right_gaze_local_norm = np.linalg.norm(right_gaze_local)
            if right_gaze_local_norm > 0:
                right_gaze_local = right_gaze_local / right_gaze_local_norm
        else:
            right_gaze_local = right_gaze_local_raw
        
        # Сохраняем сглаженные векторы для следующего кадра
        self._last_left_gaze_local = left_gaze_local
        self._last_right_gaze_local = right_gaze_local
        
        # Усредняем сглаженные локальные направления взгляда
        avg_gaze_local = (left_gaze_local + right_gaze_local) / 2.0
        avg_gaze_local_norm = np.linalg.norm(avg_gaze_local)
        if avg_gaze_local_norm > 0:
            avg_gaze_local = avg_gaze_local / avg_gaze_local_norm
        
        # Дополнительно сглаживаем средний вектор на 50%
        if self._last_avg_gaze_local is not None:
            avg_gaze_local = 0.3 * self._last_avg_gaze_local + 0.1 * avg_gaze_local
            avg_gaze_local_norm = np.linalg.norm(avg_gaze_local)
            if avg_gaze_local_norm > 0:
                avg_gaze_local = avg_gaze_local / avg_gaze_local_norm
        
        # Сохраняем средний вектор для следующего кадра
        self._last_avg_gaze_local = avg_gaze_local
        
        # Используем локальный вектор взгляда (без преобразования в глобальную систему)
        avg_gaze_local_final = avg_gaze_local
        
        # Сохраняем локальный вектор для использования в калибровке
        self._last_gaze_local = avg_gaze_local_final


        # Проецируем центры глазных яблок на 2D
        left_eyeball_center_2d = project_3d_to_2d(left_eyeball_center_3d, image.shape)
        right_eyeball_center_2d = project_3d_to_2d(right_eyeball_center_3d, image.shape)

        # Проецируем центры зрачков на 2D
        left_iris_center_2d = project_3d_to_2d(left_iris_center_3d, image.shape)
        right_iris_center_2d = project_3d_to_2d(right_iris_center_3d, image.shape)

        # Проецируем радиус сферы на 2D (приблизительно)
        height, width = image.shape[:2]
        left_radius_2d = left_eyeball_radius_3d * width
        right_radius_2d = right_eyeball_radius_3d * width

        annotated_image = image.copy()
        
        # В минимальном режиме не рисуем детали глаз
        if not self.minimal_mode:
            annotated_image = visualization.draw_eye_points(
                annotated_image,
                left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d,
                right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d,
                left_iris_center_2d, right_iris_center_2d,
                left_eyeball_center_2d, right_eyeball_center_2d,
                left_radius_2d, right_radius_2d,
                left_eyeball_center_3d, right_eyeball_center_3d,
                left_sphere_points, right_sphere_points,
                left_iris_points_2d, right_iris_points_2d,
                image.shape,
                left_gaze_local,
                right_gaze_local,
                avg_gaze_local_final
            )

        return annotated_image

    def process_video(self, source: int = 0) -> None:
        """
        Обрабатывает видео с веб-камеры или файла.

        Параметры:
            source: Индекс камеры или путь к видео файлу.
        """
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"Ошибка: Не удалось открыть источник {source}")
            return
        
        # Получаем разрешение экрана
        import tkinter as tk
        root = tk.Tk()
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.destroy()
        
        # Импортируем калибратор
        import calibration
        calibrator = calibration.GazeCalibrator(screen_width, screen_height)
        
        # Последний локальный вектор взгляда
        last_gaze_local = None
        
        # Создаем окно в полноэкранном режиме сразу при запуске
        cv2.namedWindow('Eye Tracker', cv2.WINDOW_NORMAL)
        cv2.setWindowProperty('Eye Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame = self.process_frame(frame)
            if processed_frame is not None:
                frame = processed_frame
                # Получаем локальный вектор из последнего кадра
                if hasattr(self, '_last_gaze_local'):
                    last_gaze_local = self._last_gaze_local
            
            # Отрисовываем интерфейс калибровки если идет калибровка
            if calibrator.is_calibrating:
                frame = calibrator.draw_calibration_ui(frame)
            
            # Если калибровка завершена, показываем предсказанную точку (крестик)
            if calibrator.calibration_complete and last_gaze_local is not None:
                predicted_point = calibrator.predict_screen_point(last_gaze_local)
                if predicted_point:
                    # Масштабируем координаты на размер окна
                    height, width = frame.shape[:2]
                    img_x = int(predicted_point[0] * width / screen_width)
                    img_y = int(predicted_point[1] * height / screen_height)
                    
                    # Рисуем крестик (белый, толщина 2)
                    cross_size = 15
                    cv2.line(frame, 
                            (img_x - cross_size, img_y), 
                            (img_x + cross_size, img_y), 
                            (255, 255, 255), 2)
                    cv2.line(frame, 
                            (img_x, img_y - cross_size), 
                            (img_x, img_y + cross_size), 
                            (255, 255, 255), 2)
            
            # Всегда выводим инструкции на экран
            height, width = frame.shape[:2]
            instructions = []
            instructions.append("Press 'C' to calibrate")
            instructions.append("Press 'E' to toggle visualization mode")
            instructions.append("Press 'Q' to quit")
            if calibrator.is_calibrating:
                instructions.append("Look at the point and press SPACE")
            
            # Рисуем инструкции в левом верхнем углу (тонкий шрифт)
            y_offset = 30
            for i, instruction in enumerate(instructions):
                cv2.putText(frame, instruction, (10, y_offset + i * 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            
            # Растягиваем изображение на весь экран
            frame_resized = cv2.resize(frame, (screen_width, screen_height))
            cv2.imshow('Eye Tracker', frame_resized)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Начать/повторить калибровку
                calibrator.start_calibration()
                print("Calibration started. Look at the points on screen and press SPACE.")
            elif key == ord('e'):
                # Переключить режим отображения
                self.minimal_mode = not self.minimal_mode
                mode_text = "minimal" if self.minimal_mode else "full"
                print(f"Visualization mode: {mode_text}")
            elif key == ord(' '):
                # Добавить образец калибровки
                if calibrator.is_calibrating and last_gaze_local is not None:
                    if calibrator.add_calibration_sample(last_gaze_local):
                        print("Calibration completed!")
                    else:
                        print(f"Point {calibrator.current_point_index}/9 recorded.")

        cap.release()
        cv2.destroyAllWindows()

