"""
Модуль для калибровки системы отслеживания взгляда.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import cv2


class GazeCalibrator:
    """
    Класс для калибровки системы отслеживания взгляда по 4 точкам в углах экрана.
    """
    
    def __init__(self, screen_width: int, screen_height: int):
        """
        Инициализирует калибратор.
        
        Параметры:
            screen_width: Ширина экрана в пикселях.
            screen_height: Высота экрана в пикселях.
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # 9 точек калибровки: 4 угла + 4 центра сторон + 1 центр
        self.calibration_points = [
            (0, 0),  # Верхний левый угол
            (screen_width, 0),  # Верхний правый угол
            (screen_width, screen_height),  # Нижний правый угол
            (0, screen_height),  # Нижний левый угол
            (screen_width // 2, 0),  # Верхний центр
            (screen_width, screen_height // 2),  # Правый центр
            (screen_width // 2, screen_height),  # Нижний центр
            (0, screen_height // 2),  # Левый центр
            (screen_width // 2, screen_height // 2),  # Центр экрана
        ]
        
        # Собранные данные калибровки: {point_index: [gaze_vectors]}
        self.calibration_data: Dict[int, List[np.ndarray]] = {
            0: [],  # Верхний левый угол
            1: [],  # Верхний правый угол
            2: [],  # Нижний правый угол
            3: [],  # Нижний левый угол
            4: [],  # Верхний центр
            5: [],  # Правый центр
            6: [],  # Нижний центр
            7: [],  # Левый центр
            8: [],  # Центр экрана
        }
        
        self.current_point_index = 0
        self.is_calibrating = False
        self.calibration_complete = False
        
        # Матрица преобразования (будет вычислена после калибровки)
        self.transformation_matrix: Optional[np.ndarray] = None
    
    def start_calibration(self) -> None:
        """Начинает процесс калибровки."""
        self.is_calibrating = True
        self.current_point_index = 0
        self.calibration_data = {i: [] for i in range(9)}
        self.calibration_complete = False
        self.transformation_matrix = None
    
    def stop_calibration(self) -> None:
        """Останавливает процесс калибровки."""
        self.is_calibrating = False
    
    def add_calibration_sample(self, gaze_vector: np.ndarray) -> bool:
        """
        Добавляет образец калибровки для текущей точки.
        
        Параметры:
            gaze_vector: Локальный вектор взгляда (3D).
            
        Возвращает:
            bool: True если калибровка завершена, False иначе.
        """
        if not self.is_calibrating:
            return False
        
        # Добавляем образец для текущей точки
        self.calibration_data[self.current_point_index].append(gaze_vector.copy())
        
        # Вычисляем средний вектор для текущей точки
        if len(self.calibration_data[self.current_point_index]) > 0:
            avg_vector = np.mean(self.calibration_data[self.current_point_index], axis=0)
            norm = np.linalg.norm(avg_vector)
            if norm > 0:
                avg_vector = avg_vector / norm
            self.calibration_data[self.current_point_index] = [avg_vector]
        
        # Переходим к следующей точке
        self.current_point_index += 1
        
        # Проверяем, завершена ли калибровка
        if self.current_point_index >= 9:
            self._compute_transformation()
            self.is_calibrating = False
            self.calibration_complete = True
            return True
        
        return False
    
    def _compute_transformation(self) -> None:
        """
        Вычисляет матрицу преобразования из векторов взгляда в координаты экрана.
        Использует метод наименьших квадратов для решения системы уравнений.
        """
        # Собираем данные для решения
        gaze_vectors = []
        screen_points = []
        
        for i in range(9):
            if len(self.calibration_data[i]) > 0:
                # Используем средний вектор для каждой точки
                gaze_vec = self.calibration_data[i][0]
                screen_point = self.calibration_points[i]
                
                gaze_vectors.append(gaze_vec)
                screen_points.append(screen_point)
        
        if len(gaze_vectors) < 9:
            return
        
        gaze_vectors = np.array(gaze_vectors)
        screen_points = np.array(screen_points)
        
        # Используем только X и Y компоненты вектора взгляда для простоты
        # Строим систему уравнений: screen_point = A * gaze_vector_xy + b
        # Используем метод наименьших квадратов
        
        # Создаем матрицу A для X координаты экрана
        A_x = np.column_stack([gaze_vectors[:, 0], gaze_vectors[:, 1], np.ones(len(gaze_vectors))])
        b_x = screen_points[:, 0]
        
        # Создаем матрицу A для Y координаты экрана
        A_y = np.column_stack([gaze_vectors[:, 0], gaze_vectors[:, 1], np.ones(len(gaze_vectors))])
        b_y = screen_points[:, 1]
        
        # Решаем методом наименьших квадратов
        coeffs_x = np.linalg.lstsq(A_x, b_x, rcond=None)[0]
        coeffs_y = np.linalg.lstsq(A_y, b_y, rcond=None)[0]
        
        # Формируем матрицу преобразования
        self.transformation_matrix = np.array([
            [coeffs_x[0], coeffs_x[1], coeffs_x[2]],
            [coeffs_y[0], coeffs_y[1], coeffs_y[2]],
            [0, 0, 1]
        ])
    
    def predict_screen_point(self, gaze_vector: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Предсказывает точку на экране по вектору взгляда.
        
        Параметры:
            gaze_vector: Локальный вектор взгляда (3D).
            
        Возвращает:
            Tuple[int, int] | None: Координаты на экране или None если калибровка не завершена.
        """
        if not self.calibration_complete or self.transformation_matrix is None:
            return None
        
        # Используем X и Y компоненты вектора взгляда
        gaze_xy = np.array([gaze_vector[0], gaze_vector[1], 1.0])
        
        # Применяем преобразование
        screen_point = self.transformation_matrix @ gaze_xy
        
        # Ограничиваем координаты границами экрана
        x = int(np.clip(screen_point[0], 0, self.screen_width))
        y = int(np.clip(screen_point[1], 0, self.screen_height))
        
        return (x, y)
    
    def get_current_calibration_point(self) -> Tuple[int, int]:
        """
        Возвращает текущую точку калибровки.
        
        Возвращает:
            Tuple[int, int]: Координаты текущей точки калибровки.
        """
        return self.calibration_points[self.current_point_index]
    
    def draw_calibration_ui(self, image: np.ndarray) -> np.ndarray:
        """
        Отрисовывает интерфейс калибровки на изображении.
        
        Параметры:
            image: Изображение для отрисовки.
            
        Возвращает:
            np.ndarray: Изображение с интерфейсом калибровки.
        """
        if not self.is_calibrating:
            return image
        
        height, width = image.shape[:2]
        
        # Масштабируем координаты точки калибровки на размер изображения
        screen_x, screen_y = self.get_current_calibration_point()
        img_x = int(screen_x * width / self.screen_width)
        img_y = int(screen_y * height / self.screen_height)
        
        # Рисуем точку калибровки (уменьшенная в 2 раза)
        cv2.circle(image, (img_x, img_y), 10, (0, 255, 0), -1)
        cv2.circle(image, (img_x, img_y), 13, (0, 255, 0), 2)
        
        # Текст инструкции (тонкий шрифт, смещен ниже чтобы не перекрывать)
        text = f"Look at the point and press SPACE (Point {self.current_point_index + 1}/9)"
        cv2.putText(image, text, (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        return image

