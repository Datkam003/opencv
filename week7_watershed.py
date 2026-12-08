# Неделя 7: Image Segmentation with Watershed Algorithm
# Идея: считаем изображение рельефом. Задаём маркеры "точно объект" и "точно фон",
# и алгоритм "заливает водой" остальное, а там где вода встречается - проводит границу.
# Лучше всего работает на фото, где отдельные предметы (монеты, ручки, пуговицы)
# лежат на однотонном фоне. Если хочешь, замени имя файла на такое фото.
import cv2
import numpy as np

IMAGE_PATH = "pinterest.jpg"

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

h, w = img.shape[:2]
if w > 600:
    img = cv2.resize(img, (600, int(h * 600 / w)), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1) Бинаризация по Otsu (объекты белые)
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 2) Убираем шум морфологическим открытием
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

# 3) Точно фон: расширяем объекты
sure_bg = cv2.dilate(opening, kernel, iterations=3)

# 4) Точно объект: distance transform + порог
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist, 0.7 * dist.max(), 255, 0)
sure_fg = np.uint8(sure_fg)

# 5) Неизвестная область = фон - объект
unknown = cv2.subtract(sure_bg, sure_fg)

# 6) Маркеры: фон = 1, каждый объект = 2, 3, ..., неизвестное = 0
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

# 7) Watershed: границы получают значение -1
markers = cv2.watershed(img, markers)
result = img.copy()
result[markers == -1] = [0, 0, 255]  # красные границы

print("Найдено объектов:", markers.max() - 1)


def panel(title, im):
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im = im.copy()
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


dist_vis = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
top = cv2.hconcat([panel("Original", img), panel("Otsu threshold", thresh),
                   panel("Sure background", sure_bg)])
bottom = cv2.hconcat([panel("Distance transform", dist_vis), panel("Sure foreground", sure_fg),
                      panel("Watershed result", result)])
montage = cv2.vconcat([top, bottom])

cv2.imwrite("week7_result.png", montage)
cv2.imshow("Week 7: Watershed", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
