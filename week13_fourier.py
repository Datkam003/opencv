# Неделя 13: Fourier Transform (преобразование Фурье) для изображений
# Спектр показывает, какие частоты есть в изображении:
#   низкие частоты (центр спектра) = плавные области,
#   высокие частоты = границы и мелкие детали.
# Low-pass фильтр оставляет низкие частоты (размытие), high-pass - высокие (границы).
import cv2
import numpy as np

IMAGE_PATH = "pinterest.jpg"
gray = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

h, w = gray.shape
if w > 600:
    gray = cv2.resize(gray, (600, int(h * 600 / w)), interpolation=cv2.INTER_AREA)
    h, w = gray.shape

# 1) прямое преобразование: cv2.dft, затем сдвигаем нулевую частоту в центр
dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# 2) спектр амплитуд (в логарифмическом масштабе, чтобы было видно)
magnitude = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1)

# 3) маски: круг в центре (low-pass) и всё кроме круга (high-pass)
crow, ccol = h // 2, w // 2
radius = 30
mask_low = np.zeros((h, w, 2), np.float32)
cv2.circle(mask_low, (ccol, crow), radius, (1, 1), -1)
mask_high = 1 - mask_low


def apply_mask(mask):
    f_shift = dft_shift * mask
    f_ishift = np.fft.ifftshift(f_shift)
    img_back = cv2.idft(f_ishift)                       # обратное преобразование
    return cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])


low_pass = apply_mask(mask_low)
high_pass = apply_mask(mask_high)


def to_uint8(x):
    return cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def panel(title, im):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


montage = cv2.hconcat([panel("Original (gray)", gray), panel("Spectrum", to_uint8(magnitude)),
                       panel("Low-pass (blur)", to_uint8(low_pass)),
                       panel("High-pass (edges)", to_uint8(high_pass))])
cv2.imwrite("week13_result.png", montage)
cv2.imshow("Week 13: Fourier transform", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
