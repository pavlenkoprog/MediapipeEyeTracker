"""
Простая 3D визуализация точек outer_corner и center_3d.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def visualize_points() -> None:
    """
    Отрисовывает 4 точки в 3D пространстве:
    - 2 outer_corner точки (левый и правый)
    - 2 center_3d точки (левый и правый)
    """
    # Координаты outer_corner
    left_outer = np.array([-0.104177, 0.000000, 0.000000])
    right_outer = np.array([0.104177, 0.000000, 0.000000])
    
    # Вектор разницы между outer_corner и center_3d
    left_offset = np.array([-0.03, -0.03, 0])
    right_offset = np.array([0.03, -0.03, 0])
    
    # Вычисляем center_3d
    left_center_3d = left_outer + left_offset
    right_center_3d = right_outer + right_offset
    
    # Создаем 3D график
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Отрисовываем outer_corner точки
    ax.scatter(left_outer[0], left_outer[1], left_outer[2], 
               c='blue', s=200, label='Left Outer Corner', marker='o', edgecolors='black', linewidths=2)
    ax.scatter(right_outer[0], right_outer[1], right_outer[2], 
               c='green', s=200, label='Right Outer Corner', marker='o', edgecolors='black', linewidths=2)
    
    # Отрисовываем center_3d точки
    ax.scatter(left_center_3d[0], left_center_3d[1], left_center_3d[2], 
               c='red', s=200, label='Left Center 3D', marker='s', edgecolors='black', linewidths=2)
    ax.scatter(right_center_3d[0], right_center_3d[1], right_center_3d[2], 
               c='orange', s=200, label='Right Center 3D', marker='s', edgecolors='black', linewidths=2)
    
    # Линии от outer_corner к center_3d
    ax.plot([left_outer[0], left_center_3d[0]], 
            [left_outer[1], left_center_3d[1]], 
            [left_outer[2], left_center_3d[2]], 
            'b--', linewidth=3, alpha=0.7, label='Left Offset')
    ax.plot([right_outer[0], right_center_3d[0]], 
            [right_outer[1], right_center_3d[1]], 
            [right_outer[2], right_center_3d[2]], 
            'g--', linewidth=3, alpha=0.7, label='Right Offset')
    
    # Настройки осей
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    ax.set_title('3D Points: Outer Corners and Eye Centers', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    
    # Устанавливаем равные масштабы для осей
    all_points = np.array([
        left_outer, left_center_3d,
        right_outer, right_center_3d
    ])
    max_range = np.array([
        all_points[:, 0].max() - all_points[:, 0].min(),
        all_points[:, 1].max() - all_points[:, 1].min(),
        all_points[:, 2].max() - all_points[:, 2].min()
    ]).max() / 2.0
    mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
    mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
    mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Выводим координаты
    print("=" * 60)
    print("КООРДИНАТЫ ТОЧЕК")
    print("=" * 60)
    print(f"\nЛЕВЫЙ ГЛАЗ:")
    print(f"  outer_corner: x={left_outer[0]:.6f}, y={left_outer[1]:.6f}, z={left_outer[2]:.6f}")
    print(f"  center_3d: x={left_center_3d[0]:.6f}, y={left_center_3d[1]:.6f}, z={left_center_3d[2]:.6f}")
    print(f"  offset: x={left_offset[0]:.6f}, y={left_offset[1]:.6f}, z={left_offset[2]:.6f}")
    print(f"\nПРАВЫЙ ГЛАЗ:")
    print(f"  outer_corner: x={right_outer[0]:.6f}, y={right_outer[1]:.6f}, z={right_outer[2]:.6f}")
    print(f"  center_3d: x={right_center_3d[0]:.6f}, y={right_center_3d[1]:.6f}, z={right_center_3d[2]:.6f}")
    print(f"  offset: x={right_offset[0]:.6f}, y={right_offset[1]:.6f}, z={right_offset[2]:.6f}")
    print("=" * 60)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_points()

