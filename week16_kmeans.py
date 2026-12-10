import cv2
import numpy as np

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

rng = np.random.default_rng(7)
centers_true = [(120, 120), (380, 140), (250, 380)]
points = np.vstack([rng.normal(c, 35, (80, 2)) for c in centers_true]).astype(np.float32)

K = 3
_, labels, centers = cv2.kmeans(points, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
labels = labels.ravel()
print("Центры кластеров (точки):\n", centers.round(1))

colors = [(255, 120, 60), (60, 200, 60), (60, 60, 255)]
canvas_a = np.full((500, 500, 3), 255, np.uint8)
for (x, y), l in zip(points.astype(int), labels):
    cv2.circle(canvas_a, (x, y), 5, colors[l], -1)
for (x, y) in centers.astype(int):
    cv2.circle(canvas_a, (x, y), 10, (0, 0, 0), 2)
    cv2.drawMarker(canvas_a, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 16, 2)
cv2.putText(canvas_a, "K-means on points, K=3", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")
h, w = image.shape[:2]
if w > 500:
    image = cv2.resize(image, (500, int(h * 500 / w)), interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]

data = np.float32(image.reshape((-1, 3)))


def quantize(k):
    _, lab, cen = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
    cen = np.uint8(cen)
    out = cen[lab.flatten()].reshape(image.shape)
    # полоска с палитрой из k цветов
    bar = np.zeros((40, w, 3), np.uint8)
    for i, c in enumerate(cen):
        bar[:, i * w // k:(i + 1) * w // k] = c
    return np.vstack([out, bar])


def panel(title, im):
    im = im.copy()
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


orig = np.vstack([image, np.full((40, w, 3), 255, np.uint8)])
quant = [panel("Original", orig)] + [panel(f"{k} colors", quantize(k)) for k in (16, 8, 4)]
print("Color quantization: 16, 8 и 4 цвета готово")
montage_b = cv2.hconcat(quant)

cv2.imwrite("week16_points.png", canvas_a)
cv2.imwrite("week16_quantization.png", montage_b)
cv2.imshow("Week 16 A: K-means on points", canvas_a)
cv2.imshow("Week 16 B: Color quantization", montage_b)
cv2.waitKey(0)
cv2.destroyAllWindows()
