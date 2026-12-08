# Неделя 6: Image segmentation с помощью K-means clustering
# Идея: каждый пиксель = точка (R, G, B). K-means делит все пиксели на k групп по цвету,
# и каждый пиксель красится в цвет центра своей группы.
import cv2
import numpy as np

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

# для скорости уменьшаем большие картинки
h, w = image.shape[:2]
if w > 600:
    image = cv2.resize(image, (600, int(h * 600 / w)), interpolation=cv2.INTER_AREA)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 3D (высота, ширина, 3) -> 2D (число пикселей, 3) и тип float32
pixel_vals = np.float32(rgb.reshape((-1, 3)))

# критерий остановки: 100 итераций или точность 0.85
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.85)


def segment(k):
    _, labels, centers = cv2.kmeans(pixel_vals, k, None, criteria, 10,
                                    cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    segmented = centers[labels.flatten()].reshape(rgb.shape)
    return segmented, centers


seg3, centers3 = segment(3)
seg6, centers6 = segment(6)
print("k = 3, цвета центров кластеров (RGB):\n", centers3)
print("k = 6, цвета центров кластеров (RGB):\n", centers6)


def panel(title, img_rgb):
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    cv2.putText(img, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return img


montage = cv2.hconcat([panel("Original", rgb), panel("K-means k=3", seg3),
                       panel("K-means k=6", seg6)])
cv2.imwrite("week6_result.png", montage)
cv2.imshow("Week 6: K-means segmentation", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
