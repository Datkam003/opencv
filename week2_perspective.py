import cv2
import numpy as np

image = cv2.imread("pinterest.jpg")
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

h, w = image.shape[:2]


def order_points(pts):
    """Упорядочиваем точки: левая-верхняя, правая-верхняя, правая-нижняя, левая-нижняя."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]     
    rect[2] = pts[np.argmax(s)]     
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   
    rect[3] = pts[np.argmax(diff)]  
    return rect


def four_point_transform(img, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.array([[0, 0],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [0, height - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (width, height))


pts = np.array([[0.20 * w, 0.15 * h],
                [0.85 * w, 0.10 * h],
                [0.95 * w, 0.90 * h],
                [0.05 * w, 0.85 * h]], dtype="float32")

marked = image.copy()
for (x, y) in pts.astype(int):
    cv2.circle(marked, (x, y), 8, (0, 0, 255), -1)
cv2.polylines(marked, [pts.astype(np.int32)], True, (0, 255, 0), 2)

warped = four_point_transform(image, pts)
print("Размер оригинала:", image.shape, " После преобразования:", warped.shape)

cv2.imshow("Original + 4 tochki", marked)
cv2.imshow("Warped (perspective)", warped)
cv2.waitKey(0)
cv2.destroyAllWindows()
