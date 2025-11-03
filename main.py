"""
Точка входа для запуска отслеживания глаз.
"""

from eyetracker import EyeTracker


def main() -> None:
    """
    Главная функция для запуска отслеживания глаз.
    """
    tracker = EyeTracker()
    tracker.process_video(0)  # 0 - веб-камера


if __name__ == '__main__':
    main()
