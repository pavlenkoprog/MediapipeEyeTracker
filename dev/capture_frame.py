"""
Скрипт для захвата одного кадра с камеры для тестирования MediaPipe.

По нажатию пробела или 's' сохраняет текущий кадр в файл.
"""

import cv2
import os


def capture_frame():
    """
    Захватывает один кадр с камеры по нажатию кнопки.

    Кадр сохраняется в файл 'test_frame.jpg' в текущей директории.
    """
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Ошибка: не удалось открыть камеру")
        return

    print("Нажмите ПРОБЕЛ или 's' для захвата кадра, 'q' для выхода")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Ошибка: не удалось прочитать кадр")
            break

        cv2.imshow("Capture Frame - Press SPACE or 's' to capture, 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:  # 'q' или ESC
            break
        elif key == ord(" ") or key == ord("s"):  # Пробел или 's'
            script_dir = os.path.dirname(os.path.abspath(__file__))
            filename = os.path.join(script_dir, "test_frame.jpg")
            cv2.imwrite(filename, frame)
            print(f"Кадр сохранен в {filename}")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_frame()

