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
        return (x_sum / count, y_sum / count, z_sum / count)

    def compute_eyeball_center_3d(
        self,
        landmarks: any,
        eye_indices: List[int],
        inner_corner_idx: int,
        outer_corner_idx: int
    ) -> Tuple[float, float, float]:
        """
        Вычисляет центр глазного яблока (eyeball center) в 3D пространстве.

        Параметры:
            landmarks: Объект landmarks из MediaPipe.
            eye_indices: Список индексов точек контура глаза.
            inner_corner_idx: Индекс внутреннего угла глаза.
            outer_corner_idx: Индекс внешнего угла глаза.

        Возвращает:
            Tuple[float, float, float]: 3D координаты центра глазного яблока (x, y, z).
        """
        # Получаем углы глаза в 3D
        inner_corner = landmarks.landmark[inner_corner_idx]
        outer_corner = landmarks.landmark[outer_corner_idx]

        inner_3d = np.array([inner_corner.x, inner_corner.y, inner_corner.z])
        outer_3d = np.array([outer_corner.x, outer_corner.y, outer_corner.z])

        # Вычисляем центр контура глаза в 3D
        contour_center = np.array(self.get_eye_contour_center_3d(landmarks, eye_indices))

        # Вычисляем расстояние между углами глаза (ширина глаза)
        eye_width = np.linalg.norm(outer_3d - inner_3d)

        # Центр глазного яблока находится:
        # - По X и Y: в центре контура глаза (используем среднее всех точек)
        # - По Z: внутри глаза, на расстоянии примерно 1/3 ширины глаза от поверхности
        # Радиус глазного яблока примерно равен половине ширины глаза
        eyeball_radius = eye_width * 0.5
        depth_offset = eyeball_radius * 0.6  # Смещаем внутрь на ~60% радиуса

        # Центр глазного яблока: используем центр контура по X, Y, и смещаем по Z
        eyeball_x = contour_center[0]
        eyeball_y = contour_center[1]
        eyeball_z = contour_center[2] + depth_offset  # Z увеличивается при удалении

        return (float(eyeball_x), float(eyeball_y), float(eyeball_z))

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

    def draw_eye_points(
        self,
        image: np.ndarray,
        left_eye: List[Tuple[int, int]],
        right_eye: List[Tuple[int, int]],
        left_iris: List[Tuple[int, int]],
        right_iris: List[Tuple[int, int]],
        left_eyeball_center: Optional[Tuple[int, int]] = None,
        right_eyeball_center: Optional[Tuple[int, int]] = None,
        left_iris_center: Optional[Tuple[int, int]] = None,
        right_iris_center: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Отрисовывает точки вокруг глаз и зрачков.

        Параметры:
            image: Изображение для отрисовки.
            left_eye: Точки левого глаза.
            right_eye: Точки правого глаза.
            left_iris: Точки левого зрачка.
            right_iris: Точки правого зрачка.
            left_eyeball_center: Центр глазного яблока левого глаза.
            right_eyeball_center: Центр глазного яблока правого глаза.
            left_iris_center: Центр зрачка левого глаза.
            right_iris_center: Центр зрачка правого глаза.

        Возвращает:
            np.ndarray: Изображение с нарисованными точками.
        """
        # Рисуем контур левого глаза
        for point in left_eye:
            cv2.circle(image, point, 2, (0, 255, 0), -1)
        
        # Рисуем контур правого глаза
        for point in right_eye:
            cv2.circle(image, point, 2, (0, 255, 0), -1)
        
        # Рисуем точки зрачка левого глаза (синим цветом)
        for point in left_iris:
            cv2.circle(image, point, 3, (255, 0, 0), -1)
        
        # Рисуем точки зрачка правого глаза (синим цветом)
        for point in right_iris:
            cv2.circle(image, point, 3, (255, 0, 0), -1)

        # Рисуем линии контура левого глаза
        if len(left_eye) > 1:
            for i in range(len(left_eye) - 1):
                cv2.line(image, left_eye[i], left_eye[i + 1], (0, 255, 0), 1)
            cv2.line(image, left_eye[-1], left_eye[0], (0, 255, 0), 1)
        
        # Рисуем линии контура правого глаза
        if len(right_eye) > 1:
            for i in range(len(right_eye) - 1):
                cv2.line(image, right_eye[i], right_eye[i + 1], (0, 255, 0), 1)
            cv2.line(image, right_eye[-1], right_eye[0], (0, 255, 0), 1)

        # Рисуем центр глазного яблока левого глаза (красным цветом)
        if left_eyeball_center is not None:
            cv2.circle(image, left_eyeball_center, 3, (0, 0, 255), -1)

        # Рисуем центр глазного яблока правого глаза (красным цветом)
        if right_eyeball_center is not None:
            cv2.circle(image, right_eyeball_center, 3, (0, 0, 255), -1)

        # Рисуем луч от центра глазного яблока через центр зрачка (желтым цветом)
        if (left_eyeball_center is not None and left_iris_center is not None):
            # Продлеваем луч за пределы зрачка для видимости
            direction = np.array(left_iris_center, dtype=np.float64) - np.array(left_eyeball_center, dtype=np.float64)
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction = direction / norm
            # Продлеваем на расстояние, примерно равное ширине лица
            extended_point = (
                int(left_iris_center[0] + direction[0] * 500),
                int(left_iris_center[1] + direction[1] * 500)
            )
            cv2.line(image, left_eyeball_center, extended_point, (0, 255, 255), 2)

        if (right_eyeball_center is not None and right_iris_center is not None):
            # Продлеваем луч за пределы зрачка для видимости
            direction = np.array(right_iris_center, dtype=np.float64) - np.array(right_eyeball_center, dtype=np.float64)
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction = direction / norm
            # Продлеваем на расстояние, примерно равное ширине лица
            extended_point = (
                int(right_iris_center[0] + direction[0] * 500),
                int(right_iris_center[1] + direction[1] * 500)
            )
            cv2.line(image, right_eyeball_center, extended_point, (0, 255, 255), 2)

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

        # Вычисляем центры глазных яблок в 3D
        left_eyeball_center_3d = self.compute_eyeball_center_3d(
            face_landmarks,
            self.LEFT_EYE_INDICES,
            self.LEFT_EYE_INNER_CORNER,
            self.LEFT_EYE_OUTER_CORNER
        )
        right_eyeball_center_3d = self.compute_eyeball_center_3d(
            face_landmarks,
            self.RIGHT_EYE_INDICES,
            self.RIGHT_EYE_INNER_CORNER,
            self.RIGHT_EYE_OUTER_CORNER
        )

        # Вычисляем центры зрачков в 3D
        left_iris_center_3d = self.get_iris_center_3d(
            face_landmarks, self.LEFT_IRIS_INDICES
        )
        right_iris_center_3d = self.get_iris_center_3d(
            face_landmarks, self.RIGHT_IRIS_INDICES
        )

        # Проецируем центры глазных яблок на 2D
        left_eyeball_center_2d = self.project_3d_to_2d(left_eyeball_center_3d, image.shape)
        right_eyeball_center_2d = self.project_3d_to_2d(right_eyeball_center_3d, image.shape)

        # Проецируем центры зрачков на 2D
        left_iris_center_2d = self.project_3d_to_2d(left_iris_center_3d, image.shape)
        right_iris_center_2d = self.project_3d_to_2d(right_iris_center_3d, image.shape)

        annotated_image = image.copy()
        annotated_image = self.draw_eye_points(
            annotated_image, left_eye, right_eye, left_iris, right_iris,
            left_eyeball_center_2d, right_eyeball_center_2d,
            left_iris_center_2d, right_iris_center_2d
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

