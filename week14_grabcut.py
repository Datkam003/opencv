# Ты рисуешь прямоугольник вокруг нужного объекта, GrabCut сам отделяет объект от фона.
# Управление: мышью выдели прямоугольник, нажми ENTER или SPACE. C - отмена выбора.
import cv2
import numpy as np

IMAGE_PATH = "pinterest.jpg"
INTERACTIVE = True   

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

h, w = img.shape[:2]
if w > 700:
    img = cv2.resize(img, (700, int(h * 700 / w)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]

rect = (int(0.1 * w), int(0.1 * h), int(0.8 * w), int(0.8 * h))
if INTERACTIVE:
    selected = cv2.selectROI("Select object, then ENTER", img, showCrosshair=False)
    cv2.destroyAllWindows()
    if selected[2] > 10 and selected[3] > 10:
        rect = tuple(int(v) for v in selected)

mask = np.zeros(img.shape[:2], np.uint8)
bgd_model = np.zeros((1, 65), np.float64)
fgd_model = np.zeros((1, 65), np.float64)

cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
cutout = img * mask2[:, :, np.newaxis]

with_rect = img.copy()
x, y, rw, rh = rect
cv2.rectangle(with_rect, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
print("Пикселей объекта:", int(mask2.sum()), "из", mask2.size)


def panel(title, im):
    im = im.copy()
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


mask_vis = cv2.cvtColor(mask2 * 255, cv2.COLOR_GRAY2BGR)
montage = cv2.hconcat([panel("Original + rect", with_rect), panel("Mask", mask_vis),
                       panel("GrabCut result", cutout)])
cv2.imwrite("week14_result.png", montage)
cv2.imshow("Week 14: GrabCut", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
