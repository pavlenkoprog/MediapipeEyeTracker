"""
Основной модуль для отслеживания и визуализации точек глаз и зрачков через MediaPipe.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, List, Optional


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

        # Индексы точек для левого и правого глаз (Iris landmarks)
        # Левый глаз (с точки зрения модели)
        self.LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        # Правый глаз (с точки зрения модели)
        self.RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        # Зрачки (Iris landmarks)
        self.LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]
        # Углы глаз для вычисления центра глазного яблока
        self.LEFT_EYE_INNER_CORNER = 133
        self.LEFT_EYE_OUTER_CORNER = 33
        self.RIGHT_EYE_INNER_CORNER = 362
        self.RIGHT_EYE_OUTER_CORNER = 263

        # Индексы ключевых точек лица для head pose estimation
        # 3D-модель лица (в миллиметрах, примерные размеры)
        # Эти координаты взяты из стандартной 3D модели лица
        self.FACE_3D_MODEL = np.array([
            (0.0, 0.0, 0.0),           # Нос (кончик)
            (-35.0, -65.0, -65.0),     # Левая бровь
            (35.0, -65.0, -65.0),      # Правая бровь
            (-50.0, 10.0, -30.0),      # Левая щека
            (50.0, 10.0, -30.0),       # Правая щека
            (-30.0, 40.0, -40.0),      # Левая часть подбородка
            (30.0, 40.0, -40.0),       # Правая часть подбородка
        ], dtype=np.float64)

        # Соответствующие индексы landmarks MediaPipe
        self.FACE_LANDMARK_INDICES = [
            1,   # Нос
            9,   # Левая бровь
            9,   # Правая бровь (используем другой индекс)
            33,  # Левая щека
            263, # Правая щека
            175, # Левая часть подбородка
            397, # Правая часть подбородка
        ]

        # Альтернативный набор точек для более точного head pose
        self.FACE_LANDMARK_INDICES_FULL = [
            1,    # Нос
            33,   # Левый угол рта / левая щека
            61,   # Верхняя губа слева
            199,  # Верхняя губа справа
            291,  # Правый угол рта / правая щека
            389,  # Правая часть челюсти
            172,  # Левая часть челюсти
        ]

        # Калибровка камеры (примерные значения, можно улучшить калибровкой)
        self.image_shape = None
        self.camera_matrix = None
        self.dist_coeffs = None

        # Временные переменные для сохранения данных между кадрами
        self._last_head_pose = None
        self._last_gaze_vectors = None

    def get_eye_points(
        self,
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

        for idx in self.LEFT_EYE_INDICES:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            left_eye_points.append((x, y))

        for idx in self.RIGHT_EYE_INDICES:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            right_eye_points.append((x, y))

        for idx in self.LEFT_IRIS_INDICES:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            left_iris_points.append((x, y))

        for idx in self.RIGHT_IRIS_INDICES:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            right_iris_points.append((x, y))

        return left_eye_points, right_eye_points, left_iris_points, right_iris_points

    def get_iris_center_3d(
        self,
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

    def get_eye_contour_center_3d(
        self,
        landmarks: any,
        eye_indices: List[int]
    ) -> Tuple[float, float, float]:
        """
        Вычисляет центр контура глаза в 3D пространстве.

        Параметры:
            landmarks: Объект landmarks из MediaPipe.
            eye_indices: Список индексов точек контура глаза.

        Возвращает:
            Tuple[float, float, float]: 3D координаты центра контура глаза (x, y, z).
        """
        x_sum = 0.0
        y_sum = 0.0
        z_sum = 0.0

        for idx in eye_indices:
            landmark = landmarks.landmark[idx]
            x_sum += landmark.x
            y_sum += landmark.y
            z_sum += landmark.z

        count = len(eye_indices)
        center = (x_sum / count, y_sum / count, z_sum / count)
        
        return center

    def compute_eye_plane_normal(
        self,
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

        # Вычисляем нормаль через векторное произведение
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        
        # Нормализуем
        norm = np.linalg.norm(normal)
        if norm > 0:
            normal = normal / norm

        return normal

    def compute_eyeball_center_3d(
        self,
        landmarks: any,
        eye_indices: List[int],
        inner_corner_idx: int,
        outer_corner_idx: int,
        upper_lid_idx: Optional[int] = None,
        eye_name: str = "Глаз"
    ) -> Tuple[float, float, float]:
        """
        Вычисляет центр глазного яблока (eyeball center) в 3D пространстве.

        Параметры:
            landmarks: Объект landmarks из MediaPipe.
            eye_indices: Список индексов точек контура глаза.
            inner_corner_idx: Индекс внутреннего угла глаза.
            outer_corner_idx: Индекс внешнего угла глаза.
            upper_lid_idx: Индекс верхней точки века (опционально).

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

        # Вычисляем расстояние между углами глаза (ширина глаза)
        eye_width = np.linalg.norm(outer_3d - inner_3d)

        # Радиус глазного яблока (примерно 11-13 мм в реальности)
        # В нормализованных координатах MediaPipe используем пропорцию
        eyeball_radius = eye_width * 0.5  # Примерно половина ширины глаза

        # Смещение внутрь глаза (в направлении нормали к плоскости глаза)
        depth_offset = eyeball_radius * 0.6  # ~60% радиуса

        # Если есть верхняя точка века, используем нормаль плоскости
        if upper_lid_idx is not None and upper_lid_idx < len(landmarks.landmark):
            try:
                normal = self.compute_eye_plane_normal(
                    landmarks, inner_corner_idx, outer_corner_idx, upper_lid_idx
                )
                
                # Убеждаемся, что смещение направлено внутрь глаза (к камере, уменьшая Z)
                # В MediaPipe Z увеличивается при удалении от камеры
                # Смещение должно быть внутрь глаза (уменьшать Z, т.е. отрицательный Z)
                # Поэтому offset_vector = -normal * depth_offset должен иметь отрицательный Z
                
                # Вычисляем тестовый offset_vector
                test_offset = -normal * depth_offset
                
                # Если Z-компонента положительная, значит смещение идет от камеры, нужно инвертировать нормаль
                if test_offset[2] > 0:
                    normal = -normal
                    offset_vector = -normal * depth_offset
                else:
                    offset_vector = test_offset
            except Exception as e:
                # Fallback: смещение только по Z (отрицательное, к камере)
                offset_vector = np.array([0, 0, -depth_offset])
        else:
            # Fallback: используем центр контура и смещение по Z (отрицательное, к камере)
            contour_center = np.array(self.get_eye_contour_center_3d(landmarks, eye_indices))
            eye_midpoint = contour_center
            offset_vector = np.array([0, 0, -depth_offset])

        # Выводим нужные значения
        print(f"\n=== {eye_name.upper()} ===")
        print(f"eye_midpoint: x={eye_midpoint[0]:.6f}, y={eye_midpoint[1]:.6f}, z={eye_midpoint[2]:.6f}")
        print(f"eye_width: {eye_width:.6f}")
        print(f"eyeball_radius: {eyeball_radius:.6f}")
        print(f"offset_vector: x={offset_vector[0]:.6f}, y={offset_vector[1]:.6f}, z={offset_vector[2]:.6f}")
        print("=" * 60)

        # Центр глазного яблока
        eyeball_center = eye_midpoint + offset_vector

        return (float(eyeball_center[0]), float(eyeball_center[1]), float(eyeball_center[2]))

    def _init_camera_params(self, image_shape: Tuple[int, int]) -> None:
        """
        Инициализирует параметры камеры для head pose estimation.

        Параметры:
            image_shape: Размеры изображения (высота, ширина).
        """
        if self.image_shape == image_shape and self.camera_matrix is not None:
            return

        self.image_shape = image_shape
        height, width = image_shape[:2]

        # Примерная калибровка камеры (можно улучшить реальной калибровкой)
        focal_length = width
        center_x = width / 2.0
        center_y = height / 2.0

        self.camera_matrix = np.array([
            [focal_length, 0, center_x],
            [0, focal_length, center_y],
            [0, 0, 1]
        ], dtype=np.float64)

        self.dist_coeffs = np.zeros((4, 1))  # Нет искажений

    def estimate_head_pose(
        self,
        landmarks: any,
        image_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Оценивает позицию головы (head pose) используя solvePnP.

        Параметры:
            landmarks: Объект landmarks из MediaPipe.
            image_shape: Размеры изображения (высота, ширина).

        Возвращает:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: 
                (rotation_vector, translation_vector, rotation_matrix)
        """
        self._init_camera_params(image_shape)
        height, width = image_shape[:2]

        # Получаем 2D координаты выбранных точек лица
        image_points = []
        model_points = []

        # Используем более надежные точки
        landmark_indices = [1, 33, 61, 199, 291, 389, 172]
        
        for i, idx in enumerate(landmark_indices):
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                # 2D координаты в пикселях
                image_points.append([landmark.x * width, landmark.y * height])
                # Используем упрощенную 3D модель
                model_points.append(self.FACE_3D_MODEL[i % len(self.FACE_3D_MODEL)])

        image_points = np.array(image_points, dtype=np.float64)
        model_points = np.array(model_points, dtype=np.float64)

        # Решаем PnP задачу
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            # Возвращаем значения по умолчанию
            rotation_vector = np.zeros(3, dtype=np.float64)
            translation_vector = np.zeros(3, dtype=np.float64)

        # Преобразуем rotation vector в rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        return rotation_vector, translation_vector, rotation_matrix

    def rotation_matrix_to_euler(self, rotation_matrix: np.ndarray) -> Tuple[float, float, float]:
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
        self,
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

    def compute_gaze_vector_3d(
        self,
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

    def project_gaze_to_screen(
        self,
        eyeball_center_3d: Tuple[float, float, float],
        gaze_vector: np.ndarray,
        screen_plane_normal: np.ndarray,
        screen_plane_point: np.ndarray
    ) -> Optional[Tuple[float, float]]:
        """
        Проецирует луч взгляда на плоскость экрана.

        Параметры:
            eyeball_center_3d: Центр глазного яблока в 3D.
            gaze_vector: Вектор направления взгляда.
            screen_plane_normal: Нормаль к плоскости экрана.
            screen_plane_point: Точка на плоскости экрана.

        Возвращает:
            Tuple[float, float] | None: Координаты точки пересечения на экране (x, y) или None.
        """
        eyeball = np.array(eyeball_center_3d)
        screen_normal = np.array(screen_plane_normal)
        screen_point = np.array(screen_plane_point)

        # Параметрическое уравнение луча: P(t) = eyeball + t * gaze_vector
        # Уравнение плоскости: n · (P - P0) = 0
        # Решаем: n · (eyeball + t*gaze - screen_point) = 0
        # t = n · (screen_point - eyeball) / (n · gaze)

        denominator = np.dot(screen_normal, gaze_vector)

        if abs(denominator) < 1e-6:
            # Луч параллелен плоскости
            return None

        t = np.dot(screen_normal, screen_point - eyeball) / denominator

        if t < 0:
            # Луч направлен от плоскости
            return None

        # Точка пересечения
        intersection_point = eyeball + t * gaze_vector

        # Преобразуем в координаты экрана (предполагаем, что экран в плоскости XY)
        # Можно настроить под конкретную ориентацию экрана
        screen_x = intersection_point[0]
        screen_y = intersection_point[1]

        return (float(screen_x), float(screen_y))

    def get_eye_key_points_2d(
        self,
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
        self,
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
        right_eyeball_center: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Отрисовывает только ключевые точки для вычисления центра глаза и линии.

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
        if hasattr(self, '_last_head_pose') and self._last_head_pose is not None:
            _, _, rotation_matrix = self._last_head_pose
            yaw, pitch, roll = self.rotation_matrix_to_euler(rotation_matrix)
            
            # Отображаем углы поворота головы
            pose_text = f"Yaw: {yaw:.1f}  Pitch: {pitch:.1f}  Roll: {roll:.1f}"
            cv2.putText(image, pose_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return image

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
        left_eye, right_eye, left_iris, right_iris = self.get_eye_points(
            face_landmarks, image.shape
        )

        # Шаг 1: Оценка head pose
        rotation_vector, translation_vector, rotation_matrix = self.estimate_head_pose(
            face_landmarks, image.shape
        )

        # Шаг 2: Вычисляем центры глазных яблок в 3D (улучшенный метод)
        # Используем верхнюю точку века для вычисления нормали плоскости глаза
        left_upper_lid_idx = 159  # Верхняя точка левого века
        right_upper_lid_idx = 386  # Верхняя точка правого века

        left_eyeball_center_3d = self.compute_eyeball_center_3d(
            face_landmarks,
            self.LEFT_EYE_INDICES,
            self.LEFT_EYE_INNER_CORNER,
            self.LEFT_EYE_OUTER_CORNER,
            left_upper_lid_idx,
            "ЛЕВЫЙ ГЛАЗ"
        )
        right_eyeball_center_3d = self.compute_eyeball_center_3d(
            face_landmarks,
            self.RIGHT_EYE_INDICES,
            self.RIGHT_EYE_INNER_CORNER,
            self.RIGHT_EYE_OUTER_CORNER,
            right_upper_lid_idx,
            "ПРАВЫЙ ГЛАЗ"
        )

        # Вычисляем центры зрачков в 3D
        left_iris_center_3d = self.get_iris_center_3d(
            face_landmarks, self.LEFT_IRIS_INDICES
        )
        right_iris_center_3d = self.get_iris_center_3d(
            face_landmarks, self.RIGHT_IRIS_INDICES
        )

        # Получаем ключевые точки глаза в 2D для отрисовки
        left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d = self.get_eye_key_points_2d(
            face_landmarks, image.shape,
            self.LEFT_EYE_INNER_CORNER, self.LEFT_EYE_OUTER_CORNER, left_upper_lid_idx
        )
        right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d = self.get_eye_key_points_2d(
            face_landmarks, image.shape,
            self.RIGHT_EYE_INNER_CORNER, self.RIGHT_EYE_OUTER_CORNER, right_upper_lid_idx
        )

        # Шаг 3: Вычисляем векторы направления взгляда
        left_gaze_vector = self.compute_gaze_vector_3d(
            left_eyeball_center_3d,
            left_iris_center_3d,
            rotation_matrix
        )
        right_gaze_vector = self.compute_gaze_vector_3d(
            right_eyeball_center_3d,
            right_iris_center_3d,
            rotation_matrix
        )

        # Средний вектор взгляда для более стабильной оценки
        avg_gaze_vector = (left_gaze_vector + right_gaze_vector) / 2.0
        avg_gaze_vector = avg_gaze_vector / np.linalg.norm(avg_gaze_vector)

        # Сохраняем данные для использования в отрисовке
        self._last_head_pose = (rotation_vector, translation_vector, rotation_matrix)
        self._last_gaze_vectors = (left_gaze_vector, right_gaze_vector, avg_gaze_vector)

        # Проецируем центры глазных яблок на 2D
        left_eyeball_center_2d = self.project_3d_to_2d(left_eyeball_center_3d, image.shape)
        right_eyeball_center_2d = self.project_3d_to_2d(right_eyeball_center_3d, image.shape)

        # Проецируем центры зрачков на 2D
        left_iris_center_2d = self.project_3d_to_2d(left_iris_center_3d, image.shape)
        right_iris_center_2d = self.project_3d_to_2d(right_iris_center_3d, image.shape)

        annotated_image = image.copy()
        annotated_image = self.draw_eye_points(
            annotated_image,
            left_inner_2d, left_outer_2d, left_upper_lid_2d, left_eye_midpoint_2d,
            right_inner_2d, right_outer_2d, right_upper_lid_2d, right_eye_midpoint_2d,
            left_iris_center_2d, right_iris_center_2d,
            left_eyeball_center_2d, right_eyeball_center_2d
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


def main() -> None:
    """
    Главная функция для запуска отслеживания глаз.
    """
    tracker = EyeTracker()
    tracker.process_video(0)  # 0 - веб-камера


if __name__ == '__main__':
    main()

