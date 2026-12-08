# Неделя 3: Image resizing with OpenCV
import cv2

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

h, w = image.shape[:2]
print("Оригинал: ширина =", w, ", высота =", h)

# 1) Задаём новую ширину и сохраняем пропорции (aspect ratio)
new_w = 300
ratio = new_w / w
new_h = int(h * ratio)
smaller = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
print("1) По ширине с сохранением пропорций:", smaller.shape[1], "x", smaller.shape[0])

# 2) Увеличиваем с помощью коэффициентов fx, fy
bigger = cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
print("2) Увеличение в 1.5 раза (fx, fy):", bigger.shape[1], "x", bigger.shape[0])

# 3) Свободный размер без сохранения пропорций (картинка искажается)
stretched = cv2.resize(image, (500, 200), interpolation=cv2.INTER_LINEAR)
print("3) Размер 500 x 200 (искажение):", stretched.shape[1], "x", stretched.shape[0])

# 4) Сравнение методов интерполяции при увеличении маленькой картинки
tiny = cv2.resize(image, (60, int(60 * h / w)), interpolation=cv2.INTER_AREA)
nearest = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)
cubic = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)

cv2.imshow("Original", image)
cv2.imshow("1) INTER_AREA, width=300", smaller)
cv2.imshow("2) INTER_CUBIC, 1.5x", bigger)
cv2.imshow("3) Stretched 500x200", stretched)
cv2.imshow("4a) INTER_NEAREST (blocky)", nearest)
cv2.imshow("4b) INTER_CUBIC (smooth)", cubic)
cv2.waitKey(0)
cv2.destroyAllWindows()
