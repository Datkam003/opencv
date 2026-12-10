import cv2
import numpy as np

rng = np.random.default_rng(42)
SIZE = 500


def make_data(n):
    """Два класса: класс 0 (синий) вокруг (170, 170), класс 1 (красный) вокруг (330, 330)."""
    a = rng.normal((170, 170), 60, (n, 2))
    b = rng.normal((330, 330), 60, (n, 2))
    data = np.vstack([a, b]).clip(5, SIZE - 5).astype(np.float32)
    labels = np.array([0] * n + [1] * n, dtype=np.int32).reshape(-1, 1)
    return data, labels


train_data, train_labels = make_data(60)
test_data, test_labels = make_data(40)

K = 5
HAS_CV_ML = hasattr(cv2, "ml")   
if HAS_CV_ML:
    
    knn = cv2.ml.KNearest_create()
    knn.train(train_data, cv2.ml.ROW_SAMPLE, train_labels.astype(np.float32))

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(10)
    svm.setGamma(0.0001)
    svm.train(train_data, cv2.ml.ROW_SAMPLE, train_labels)

    def knn_predict(x):
        return knn.findNearest(x, K)[1]

    def svm_predict(x):
        return svm.predict(x)[1]
else:
    
    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
    except ImportError:
        raise SystemExit("В этом OpenCV нет cv2.ml. Установи scikit-learn командой:\n"
                         "  python3 -m pip install scikit-learn\n"
                         "или поставь версию OpenCV с модулем ml:\n"
                         "  python3 -m pip install \"opencv-python<5\"")
    print("cv2.ml недоступен, использую scikit-learn (алгоритмы те же: kNN и SVM)")
    knn = KNeighborsClassifier(n_neighbors=K).fit(train_data, train_labels.ravel())
    svm = SVC(kernel="rbf", C=10, gamma=0.0001).fit(train_data, train_labels.ravel())

    def knn_predict(x):
        return knn.predict(x)

    def svm_predict(x):
        return svm.predict(x)

knn_acc = float(np.mean(knn_predict(test_data).astype(np.int32).ravel() == test_labels.ravel()))
svm_acc = float(np.mean(svm_predict(test_data).astype(np.int32).ravel() == test_labels.ravel()))

print(f"kNN (k={K}) точность на тестовых точках: {knn_acc * 100:.1f}%")
print(f"SVM (RBF)  точность на тестовых точках: {svm_acc * 100:.1f}%")

BLUE, RED = (255, 120, 60), (60, 60, 255)            
BLUE_BG, RED_BG = (255, 225, 210), (210, 210, 255)   


def draw_panel(title, predict_fn, acc):
    canvas = np.full((SIZE, SIZE, 3), 255, np.uint8)
    
    step = 5
    xs, ys = np.meshgrid(np.arange(0, SIZE, step), np.arange(0, SIZE, step))
    grid = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
    pred = predict_fn(grid).ravel().astype(int)
    for (x, y), p in zip(grid.astype(int), pred):
        cv2.rectangle(canvas, (x, y), (x + step, y + step), RED_BG if p else BLUE_BG, -1)
    
    for (x, y), l in zip(train_data.astype(int), train_labels.ravel()):
        cv2.circle(canvas, (x, y), 5, RED if l else BLUE, -1)
    for (x, y), l in zip(test_data.astype(int), test_labels.ravel()):
        cv2.rectangle(canvas, (x - 4, y - 4), (x + 4, y + 4), RED if l else BLUE, 1)
    cv2.putText(canvas, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(canvas, f"accuracy {acc * 100:.0f}%", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return canvas


knn_panel = draw_panel(f"kNN (k={K})", knn_predict, knn_acc)
svm_panel = draw_panel("SVM (RBF)", svm_predict, svm_acc)
montage = cv2.hconcat([knn_panel, svm_panel])

cv2.imwrite("week15_result.png", montage)
cv2.imshow("Week 15: kNN vs SVM (circles=train, squares=test)", montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
