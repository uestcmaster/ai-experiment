import os
import numpy as np
import pandas as pd

from skimage.io import imread
from skimage.transform import resize

from sklearn import svm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def make_adaboost(base_model, n_estimators=50, learning_rate=0.5, random_state=1):
    return AdaBoostClassifier(
        estimator=base_model,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state
    )


def extract_rgb_hist_feature(image_path):
    """
    读取图像，并提取 RGB 三通道直方图特征。
    每个通道 256 维，总共 768 维。
    """
    image = imread(image_path)

    # 灰度图转 RGB
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)

    # RGBA 图像去掉 A 通道
    if image.shape[2] == 4:
        image = image[:, :, :3]

    # 调整大小为 64 x 64 x 3
    img_resized = resize(
        image,
        (64, 64, 3),
        anti_aliasing=True
    )

    # resize 后通常是 0~1 浮点数，转为 0~255 整数
    img_scaled = np.clip(img_resized * 255, 0, 255).astype("uint8")

    R = np.bincount(img_scaled[:, :, 0].flatten(), minlength=256)
    G = np.bincount(img_scaled[:, :, 1].flatten(), minlength=256)
    B = np.bincount(img_scaled[:, :, 2].flatten(), minlength=256)

    feature = np.concatenate((R, G, B)).astype("float32")

    # 归一化，防止不同图片统计量尺度差异过大
    feature = feature / np.sum(feature)

    return feature


def load_cat_data(filepath):
    """
    读取 cat-breeds 文件夹中的图片。
    文件夹名作为类别名。
    """
    X = []
    Y = []

    class_names = sorted(os.listdir(filepath))

    # 只保留文件夹
    class_names = [
        name for name in class_names
        if os.path.isdir(os.path.join(filepath, name))
    ]

    print("类别名称：", class_names)

    for label, class_name in enumerate(class_names):
        img_dir = os.path.join(filepath, class_name)

        for img_name in os.listdir(img_dir):
            img_path = os.path.join(img_dir, img_name)

            if not img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue

            try:
                feature = extract_rgb_hist_feature(img_path)
                X.append(feature)
                Y.append(label)
            except Exception as e:
                print(f"读取图像失败：{img_path}, 错误：{e}")

    X = np.array(X)
    Y = np.array(Y)

    return X, Y, class_names


def evaluate_model(model, X_train, X_test, Y_train, Y_test):
    """
    训练模型并返回训练集和测试集准确率。
    """
    model.fit(X_train, Y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(Y_train, train_pred)
    test_acc = accuracy_score(Y_test, test_pred)

    return train_acc, test_acc


def main():
    filepath = "datasets/cat-breeds"
    os.makedirs("result", exist_ok=True)

    X, Y, class_names = load_cat_data(filepath)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=1,
        stratify=Y
    )

    results = []

    # =========================
    # 1. Fisher 线性判别
    # =========================
    fisher_models = [
        (
            "Fisher",
            "solver=svd, shrinkage=None, n_components=2",
            make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="svd",
                    shrinkage=None,
                    n_components=2
                )
            )
        ),
        (
            "Fisher",
            "solver=lsqr, shrinkage=auto",
            make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="lsqr",
                    shrinkage="auto"
                )
            )
        ),
        (
            "Fisher",
            "solver=eigen, shrinkage=auto",
            make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="eigen",
                    shrinkage="auto"
                )
            )
        )
    ]

    # =========================
    # 2. SVM 支持向量机
    # =========================
    svm_models = [
        (
            "SVM",
            "C=10, kernel=rbf, gamma=scale, decision_function_shape=ovo",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=10,
                    kernel="rbf",
                    gamma="scale",
                    decision_function_shape="ovo"
                )
            )
        ),
        (
            "SVM",
            "C=1, kernel=linear, gamma=scale, decision_function_shape=ovr",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=1,
                    kernel="linear",
                    gamma="scale",
                    decision_function_shape="ovr"
                )
            )
        ),
        (
            "SVM",
            "C=50, kernel=rbf, gamma=auto, decision_function_shape=ovr",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=50,
                    kernel="rbf",
                    gamma="auto",
                    decision_function_shape="ovr"
                )
            )
        )
    ]

    # =========================
    # 3. Adaboost
    # =========================
    adaboost_models = []

    base1 = DecisionTreeClassifier(
        max_depth=1,
        criterion="gini",
        random_state=1
    )

    base2 = DecisionTreeClassifier(
        max_depth=2,
        criterion="gini",
        random_state=1
    )

    base3 = DecisionTreeClassifier(
        max_depth=3,
        criterion="entropy",
        random_state=1
    )

    adaboost_models.append(
        (
            "Adaboost",
            "max_depth=1, n_estimators=50, learning_rate=0.5",
            make_adaboost(base1, n_estimators=50, learning_rate=0.5)
        )
    )

    adaboost_models.append(
        (
            "Adaboost",
            "max_depth=2, n_estimators=100, learning_rate=0.3",
            make_adaboost(base2, n_estimators=100, learning_rate=0.3)
        )
    )

    adaboost_models.append(
        (
            "Adaboost",
            "max_depth=3, n_estimators=150, learning_rate=0.2",
            make_adaboost(base3, n_estimators=150, learning_rate=0.2)
        )
    )

    all_models = fisher_models + svm_models + adaboost_models

    print("========== cat-breeds 猫的品种分类 ==========")

    for method, params, model in all_models:
        try:
            train_acc, test_acc = evaluate_model(
                model,
                X_train,
                X_test,
                Y_train,
                Y_test
            )

            print(f"{method:10s} | {params}")
            print(f"训练集分类准确率: {train_acc:.4f}")
            print(f"测试集分类准确率: {test_acc:.4f}")
            print("-" * 60)

            results.append({
                "数据集": "cat-breeds",
                "分类算法": method,
                "参数设置": params,
                "训练集分类准确率": train_acc,
                "测试集分类准确率": test_acc
            })

        except Exception as e:
            print(f"{method} 在参数 {params} 下运行失败：{e}")
            print("-" * 60)

    result_df = pd.DataFrame(results)
    result_df.to_csv("result/cat_results.csv", index=False, encoding="utf-8-sig")

    print("结果已保存到 result/cat_results.csv")


if __name__ == "__main__":
    main()