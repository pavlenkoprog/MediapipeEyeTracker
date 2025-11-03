"""
Константы для работы с MediaPipe Face Mesh.
"""

import numpy as np
from typing import List


# Индексы точек для левого и правого глаз (Eye landmarks)
LEFT_EYE_INDICES: List[int] = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES: List[int] = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Индексы точек зрачков (Iris landmarks)
LEFT_IRIS_INDICES: List[int] = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES: List[int] = [473, 474, 475, 476, 477]

# Индексы углов глаз для вычисления центра глазного яблока
LEFT_EYE_INNER_CORNER: int = 133
LEFT_EYE_OUTER_CORNER: int = 33
RIGHT_EYE_INNER_CORNER: int = 362
RIGHT_EYE_OUTER_CORNER: int = 263

# Индексы верхних точек век
LEFT_UPPER_LID_IDX: int = 159
RIGHT_UPPER_LID_IDX: int = 386

# Индексы ключевых точек лица для head pose estimation
FACE_LANDMARK_INDICES: List[int] = [1, 33, 61, 199, 291, 389, 172]

# 3D-модель лица (в миллиметрах, примерные размеры)
FACE_3D_MODEL: np.ndarray = np.array([
    (0.0, 0.0, 0.0),           # Нос (кончик)
    (-35.0, -65.0, -65.0),     # Левая бровь
    (35.0, -65.0, -65.0),      # Правая бровь
    (-50.0, 10.0, -30.0),      # Левая щека
    (50.0, 10.0, -30.0),       # Правая щека
    (-30.0, 40.0, -40.0),      # Левая часть подбородка
    (30.0, 40.0, -40.0),       # Правая часть подбородка
], dtype=np.float64)

# Фиксированные значения размера глаза (для вычисления центра глазного яблока)
EYE_WIDTH: float = 0.06
EYEBALL_RADIUS: float = 0.03
DEPTH_OFFSET_FACTOR: float = 0.6  # ~60% радиуса для смещения внутрь глаза
MAX_EYEBALL_RADIUS: float = 0.07  # Максимальный радиус глазного яблока

