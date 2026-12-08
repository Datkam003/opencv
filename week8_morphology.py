# Неделя 8: Python OpenCV - Morphological Operations
# Все 7 операций: erosion, dilation, opening, closing, gradient, top hat, black hat.
# Работают на бинарном изображении с помощью ядра (kernel).
import cv2
import numpy as np

image = cv2.imread("pinterest.jpg", 0)  # 0 = читаем сразу серым
if image is None:
    raise SystemExit("Не найден файл pinterest.jpg рядом с этим скриптом")

h, w = image.shape[:2]
if w > 600:
    image = cv2.resize(image, (600, int(h * 600 / w)), interpolation=cv2.INTER_AREA)

# бинаризация по Otsu и инверсия, чтобы объект был белым
binr = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
invert = cv2.bitwise_not(binr)

kernel = np.ones((5, 5), np.uint8)

erosion = cv2.erode(invert, kernel, iterations=1)
dilation = cv2.dilate(invert, kernel, iterations=1)
opening = cv2.morphologyEx(invert, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(invert, cv2.MORPH_CLOSE, kernel)
gradient = cv2.morphologyEx(invert, cv2.MORPH_GRADIENT, kernel)
tophat = cv2.morphologyEx(invert, cv2.MORPH_TOPHAT, kernel)
blackhat = cv2.morphologyEx(invert, cv2.MORPH_BLACKHAT, kernel)


def panel(title, im):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


names = [("Binary (inverted)", invert), ("Erosion", erosion), ("Dilation", dilation),
         ("Opening", opening), ("Closing", closing), ("Gradient", gradient),
         ("Top hat", tophat), ("Black hat", blackhat)]
panels = [panel(n, im) for n, im in names]
montage = cv2.vconcat([cv2.hconcat(panels[:4]), cv2.hconcat(panels[4:])])

cv2.imwrite("week8_result.png", montage)
cv2.imshow("Week 8: Morphological operations", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
