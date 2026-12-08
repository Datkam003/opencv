# Неделя 11: модуль imgcodecs (чтение, запись, кодирование изображений)
# Пример: сжатие изображения с разным качеством JPEG и разным уровнем PNG.
import os
import cv2

IMAGE_PATH = "pinterest.jpg"
image = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)   # imread: цветное изображение
if image is None:
    raise SystemExit(f"Не найден файл {IMAGE_PATH} рядом с этим скриптом")

os.makedirs("compressed", exist_ok=True)
print("Размер исходного файла:", os.path.getsize(IMAGE_PATH) // 1024, "KB")
print("Размер в памяти (пиксели):", image.shape, "=", image.nbytes // 1024, "KB\n")

# imwrite: JPEG с разным качеством (0..100)
print("JPEG:")
for q in (95, 75, 50, 25, 10):
    path = f"compressed/quality_{q}.jpg"
    cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, q])
    print(f"  quality={q:3d}  ->  {os.path.getsize(path) // 1024} KB")

# imwrite: PNG без потерь, уровень сжатия 0..9
print("PNG (без потерь):")
for c in (0, 3, 9):
    path = f"compressed/png_level_{c}.png"
    cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, c])
    print(f"  compression={c}  ->  {os.path.getsize(path) // 1024} KB")

# imencode / imdecode: сжатие в памяти без записи файла
ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 10])
decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
psnr_95 = cv2.PSNR(image, cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR))
psnr_10 = cv2.PSNR(image, decoded)
print(f"\nPSNR (чем больше, тем ближе к оригиналу): quality=95 -> {psnr_95:.1f} dB, quality=10 -> {psnr_10:.1f} dB")

# показываем оригинал и результат с сильным сжатием
q95 = cv2.imread("compressed/quality_95.jpg")
q10 = cv2.imread("compressed/quality_10.jpg")


def panel(title, im, width=400):
    hh, ww = im.shape[:2]
    im = cv2.resize(im, (width, int(hh * width / ww))).copy()
    cv2.putText(im, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


panels = [panel("Original", image), panel("JPEG quality 95", q95), panel("JPEG quality 10", q10)]
height = min(p.shape[0] for p in panels)
montage = cv2.hconcat([p[:height] for p in panels])
cv2.imwrite("week11_result.png", montage)
cv2.imshow("Week 11: Image compression", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
