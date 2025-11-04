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
import head_pose
import visualization
from geometry import project_3d_to_2d


class EyeTracker:
    """
    Класс для отслеживания глаз и зрачков с использованием MediaPipe Face Mesh.
    """

    def __init__(self) -> None:
        """
        Инициализирует MediaPipe Face Mesh для отслеживания лица.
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

        # Инициализируем head pose estimator
        self.head_pose_estimator = head_pose.HeadPoseEstimator()

        # Временные переменные для сохранения данных между кадрами
        self._last_head_pose = None
        self._last_gaze_vectors = None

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

        # Шаг 1: Оценка head pose
        rotation_vector, translation_vector, rotation_matrix = self.head_pose_estimator.estimate_head_pose(
            face_landmarks, image.shape
        )

        # Шаг 2: Вычисляем центры глазных яблок в 3D
        left_eyeball_center_3d, left_eyeball_radius_3d, left_sphere_points = eye_calculations.compute_eyeball_center_3d(
            face_landmarks,
            constants.LEFT_EYE_INDICES,
            "ЛЕВЫЙ ГЛАЗ"
        )
        right_eyeball_center_3d, right_eyeball_radius_3d, right_sphere_points = eye_calculations.compute_eyeball_center_3d(
            face_landmarks,
            constants.RIGHT_EYE_INDICES,
            "ПРАВЫЙ ГЛАЗ"
        )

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
        left_gaze_local = np.array(left_iris_center_3d) - np.array(left_eyeball_center_3d)
        left_gaze_local_norm = np.linalg.norm(left_gaze_local)
        if left_gaze_local_norm > 0:
            left_gaze_local = left_gaze_local / left_gaze_local_norm
        
        right_gaze_local = np.array(right_iris_center_3d) - np.array(right_eyeball_center_3d)
        right_gaze_local_norm = np.linalg.norm(right_gaze_local)
        if right_gaze_local_norm > 0:
            right_gaze_local = right_gaze_local / right_gaze_local_norm
        
        # Усредняем локальные направления взгляда
        avg_gaze_local = (left_gaze_local + right_gaze_local) / 2.0        
        
        # Инвертируем средний вектор (меняем направление на противоположное)
        
        # Вычисляем векторы направления взгляда для отображения индивидуальных
        left_gaze_vector = eye_calculations.compute_gaze_vector_3d(
            left_eyeball_center_3d,
            left_iris_center_3d,
            rotation_matrix
        )
        right_gaze_vector = eye_calculations.compute_gaze_vector_3d(
            right_eyeball_center_3d,
            right_iris_center_3d,
            rotation_matrix
        )        
        
        # Выводим значения векторов в консоль
        print("\n=== ВЕКТОРЫ ВЗГЛЯДА ===")
        print(f"left_gaze_local: x={left_gaze_local[0]:.6f}, y={left_gaze_local[1]:.6f}, z={left_gaze_local[2]:.6f}")
        print(f"right_gaze_local: x={right_gaze_local[0]:.6f}, y={right_gaze_local[1]:.6f}, z={right_gaze_local[2]:.6f}")
        print(f"avg_gaze_local: x={avg_gaze_local[0]:.6f}, y={avg_gaze_local[1]:.6f}, z={avg_gaze_local[2]:.6f}")
        print(f"left_gaze_vector (world): x={left_gaze_vector[0]:.6f}, y={left_gaze_vector[1]:.6f}, z={left_gaze_vector[2]:.6f}")
        print(f"right_gaze_vector (world): x={right_gaze_vector[0]:.6f}, y={right_gaze_vector[1]:.6f}, z={right_gaze_vector[2]:.6f}")

        print("=" * 60)

        # Сохраняем данные для использования в отрисовке
        self._last_head_pose = (rotation_vector, translation_vector, rotation_matrix)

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
            avg_gaze_local,
            self._last_head_pose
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

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame = self.process_frame(frame)
            if processed_frame is not None:
                frame = processed_frame

            cv2.imshow('Eye Tracker', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

