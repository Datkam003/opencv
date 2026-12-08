# Неделя 12: Hough Line Transform (поиск прямых линий)
# HoughLines  - находит бесконечные линии (rho, theta)
# HoughLinesP - находит отрезки (вероятностный вариант, быстрее и точнее для картинок)
# Сначала нужен детектор границ (Canny). Лучше всего работает на фото с прямыми линиями
# (дорога, здание, тетрадь, стол).
import cv2
import numpy as np

IMAGE_PATH = "pinterest.jpg"
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

h, w = image.shape[:2]
if w > 800:
    image = cv2.resize(image, (800, int(h * 800 / w)), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 200, None, 3)

# --- 1) стандартное преобразование Хафа ---
result_lines = image.copy()
lines = cv2.HoughLines(edges, 1, np.pi / 180, 120)   # rho=1 px, theta=1 градус, порог=120 голосов
if lines is not None:
    for rho, theta in lines.reshape(-1, 2)[:50]:   # reshape: работает в разных версиях OpenCV
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * a))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * a))
        cv2.line(result_lines, pt1, pt2, (0, 0, 255), 2, cv2.LINE_AA)
print("HoughLines: найдено линий =", 0 if lines is None else len(lines))

# --- 2) вероятностное преобразование Хафа ---
result_p = image.copy()
lines_p = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, None, 50, 10)  # minLineLength=50, maxLineGap=10
if lines_p is not None:
    for x1, y1, x2, y2 in lines_p.reshape(-1, 4):
        cv2.line(result_p, (x1, y1), (x2, y2), (0, 0, 255), 3, cv2.LINE_AA)
print("HoughLinesP: найдено отрезков =", 0 if lines_p is None else len(lines_p))


def panel(title, im):
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im = im.copy()
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


montage = cv2.hconcat([panel("Original", image), panel("Canny edges", edges),
                       panel("HoughLines", result_lines), panel("HoughLinesP", result_p)])
cv2.imwrite("week12_result.png", montage)
cv2.imshow("Week 12: Hough lines", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
