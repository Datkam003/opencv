# Неделя 5: Canny Edge Detection
# Canny: сглаживание -> градиент -> подавление не-максимумов -> двойной порог.
import cv2
import numpy as np

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Пример из документации: edges = cv.Canny(img, 100, 200)
edges_default = cv2.Canny(gray, 100, 200)

# Разные пороги minVal, maxVal
edges_low = cv2.Canny(gray, 30, 90)       # много границ (и шума)
edges_high = cv2.Canny(gray, 200, 300)    # только самые сильные границы

# С предварительным размытием шум уменьшается
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
edges_blur = cv2.Canny(blur, 100, 200)

for name, e in [("30-90", edges_low), ("100-200", edges_default),
                ("200-300", edges_high), ("blur + 100-200", edges_blur)]:
    print(f"Пороги {name}: найдено пикселей границы =", int(np.count_nonzero(e)))


def panel(title, img, width=320):
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


panels = [panel("Original", image),
          panel("Canny 30-90", edges_low),
          panel("Canny 100-200", edges_default),
          panel("Canny 200-300", edges_high),
          panel("Blur + Canny", edges_blur)]
height = min(p.shape[0] for p in panels)
panels = [p[:height] for p in panels]
montage = cv2.hconcat(panels)

cv2.imwrite("week5_result.png", montage)
cv2.imshow("Week 5: Canny edge detection", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
