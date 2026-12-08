# Неделя 4: 7 фильтров для выделения границ (edge detection)
# variance, range, Roberts, Kirsch, Prewitt, Sobel, Gaussian + gradient + Canny
import cv2
import numpy as np

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
g = gray.astype(np.float32)


def to_uint8(x):
    """Приводим результат к диапазону 0..255 для показа."""
    return cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def magnitude(gx, gy):
    return np.sqrt(gx ** 2 + gy ** 2)


# 1) Variance filter: дисперсия яркости в окне 3x3 (на границах она большая)
mean = cv2.blur(g, (3, 3))
mean_sq = cv2.blur(g * g, (3, 3))
variance = np.maximum(mean_sq - mean * mean, 0)

# 2) Range filter: max - min в окне 3x3
kernel = np.ones((3, 3), np.uint8)
range_f = cv2.dilate(gray, kernel).astype(np.float32) - cv2.erode(gray, kernel).astype(np.float32)

# 3) Roberts: ядра 2x2
rx = np.array([[1, 0], [0, -1]], dtype=np.float32)
ry = np.array([[0, 1], [-1, 0]], dtype=np.float32)
roberts = magnitude(cv2.filter2D(g, -1, rx), cv2.filter2D(g, -1, ry))

# 4) Kirsch: 8 направлений, берём максимальный отклик
kirsch_kernels = [
    [[5, 5, 5], [-3, 0, -3], [-3, -3, -3]],
    [[5, 5, -3], [5, 0, -3], [-3, -3, -3]],
    [[5, -3, -3], [5, 0, -3], [5, -3, -3]],
    [[-3, -3, -3], [5, 0, -3], [5, 5, -3]],
    [[-3, -3, -3], [-3, 0, -3], [5, 5, 5]],
    [[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],
    [[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]],
    [[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],
]
kirsch = np.max([cv2.filter2D(g, -1, np.array(k, dtype=np.float32))
                 for k in kirsch_kernels], axis=0)

# 5) Prewitt
px = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
py = px.T
prewitt = magnitude(cv2.filter2D(g, -1, px), cv2.filter2D(g, -1, py))

# 6) Sobel
sobel = magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                  cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))

# 7) Gaussian + градиент, затем утончение методом Canny
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
canny = cv2.Canny(blur, 100, 200)

results = [
    ("Original", image),
    ("1 Variance", to_uint8(np.sqrt(variance))),  # sqrt для лучшей видимости
    ("2 Range", to_uint8(range_f)),
    ("3 Roberts", to_uint8(roberts)),
    ("4 Kirsch", to_uint8(kirsch)),
    ("5 Prewitt", to_uint8(prewitt)),
    ("6 Sobel", to_uint8(sobel)),
    ("7 Gauss+Canny", canny),
]


def panel(title, img, width=320):
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)))
    if img.ndim == 2:  # серое -> BGR, чтобы можно было склеить с цветным оригиналом
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


panels = [panel(t, im) for t, im in results]
height = min(p.shape[0] for p in panels)
panels = [p[:height] for p in panels]
montage = cv2.vconcat([cv2.hconcat(panels[:4]), cv2.hconcat(panels[4:])])

cv2.imwrite("week4_result.png", montage)
cv2.imshow("Week 4: 7 edge filters", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
