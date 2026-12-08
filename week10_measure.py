# Неделя 10: измерение размеров объектов (object measuring) с OpenCV
# Идея: в кадре есть эталон с известным размером (например монета). Самый ЛЕВЫЙ объект
# считается эталоном: по нему узнаём, сколько пикселей в 1 см, и меряем остальные.
import cv2
import numpy as np

IMAGE_PATH = "pinterest.jpg"
REF_WIDTH_CM = 2.4   # реальная ширина эталона (самого левого объекта), см. Поменяй под свой предмет
MIN_AREA = 500       # объекты меньше этой площади (в пикселях) считаем шумом

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

h, w = image.shape[:2]
if w > 800:
    image = cv2.resize(image, (800, int(h * 800 / w)), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (7, 7), 0)

# границы -> немного "склеиваем" разрывы
edged = cv2.Canny(blur, 50, 100)
edged = cv2.dilate(edged, None, iterations=1)
edged = cv2.erode(edged, None, iterations=1)

contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
if not contours:
    raise SystemExit("Объекты не найдены. Попробуй картинку, где предметы лежат на однотонном фоне")

# сортируем слева направо: первый объект = эталон
contours.sort(key=lambda c: cv2.boundingRect(c)[0])

result = image.copy()
pixels_per_cm = None

for i, c in enumerate(contours):
    rect = cv2.minAreaRect(c)                    # повёрнутый прямоугольник вокруг объекта
    (cx, cy), (rw, rh), angle = rect
    width_px, height_px = min(rw, rh), max(rw, rh)

    if i == 0:
        pixels_per_cm = width_px / REF_WIDTH_CM  # калибровка по эталону

    width_cm = width_px / pixels_per_cm
    height_cm = height_px / pixels_per_cm

    box = cv2.boxPoints(rect).astype(int)
    cv2.drawContours(result, [box], -1, (0, 255, 0), 2)
    label = f"{width_cm:.1f} x {height_cm:.1f} cm"
    cv2.putText(result, label, (int(cx) - 50, int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2)
    print(f"Объект {i + 1}: {width_px:.0f} x {height_px:.0f} px  ->  {label}"
          + ("  (эталон)" if i == 0 else ""))

print(f"Масштаб: {pixels_per_cm:.1f} пикселей в 1 см")

cv2.imwrite("week10_result.png", result)
cv2.imshow("Week 10: Object measuring", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
