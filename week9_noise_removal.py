# Неделя 9: пример морфологических операций - удаление шума
# Добавляем к бинарному изображению шум "соль и перец" и убираем его:
#   opening (erosion -> dilation) убирает белые точки на чёрном,
#   closing (dilation -> erosion) закрывает чёрные дырки в белом.
import cv2
import numpy as np

image = cv2.imread("pinterest.jpg", 0)
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

h, w = image.shape[:2]
if w > 600:
    image = cv2.resize(image, (600, int(h * 600 / w)), interpolation=cv2.INTER_AREA)

binr = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
invert = cv2.bitwise_not(binr)

# шум: 2% белых и 2% чёрных точек
rng = np.random.default_rng(1)
noisy = invert.copy()
mask = rng.random(noisy.shape)
noisy[mask < 0.02] = 255
noisy[mask > 0.98] = 0

kernel = np.ones((3, 3), np.uint8)
opened = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, kernel, iterations=1)
closed = cv2.morphologyEx(noisy, cv2.MORPH_CLOSE, kernel, iterations=1)
cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)  # opening + closing

print("Белых пикселей: с шумом =", int(np.count_nonzero(noisy)),
      ", после очистки =", int(np.count_nonzero(cleaned)))


def panel(title, im):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


montage = cv2.vconcat([
    cv2.hconcat([panel("Noisy", noisy), panel("Opening", opened)]),
    cv2.hconcat([panel("Closing", closed), panel("Opening + Closing", cleaned)]),
])

cv2.imwrite("week9_result.png", montage)
cv2.imshow("Week 9: Noise removal", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
