import os
import numpy as np
import pandas as pd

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


def load_npha_data(filepath):
    """
    读取 NPHA 数据集。
    默认第 1 列是标签 Y，其余列是特征 X。
    """
    dataset = pd.read_csv(filepath)

    # 如果存在非数值列，自动做 one-hot，防止报错
    dataset = pd.get_dummies(dataset)

    data = np.array(dataset)
    Y = data[:, 0].astype(int)
    X = data[:, 1:].astype(float)

    return X, Y


def evaluate_model(model, X_train, X_test, Y_train, Y_test):
    """
    训练模型并返回训练集、测试集准确率。
    """
    model.fit(X_train, Y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(Y_train, train_pred)
    test_acc = accuracy_score(Y_test, test_pred)

    return train_acc, test_acc


def main():
    filepath = "datasets/NPHA/doctor-visits-dataset.csv"
    os.makedirs("result", exist_ok=True)

    X, Y = load_npha_data(filepath)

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
            "solver=svd, shrinkage=None, n_components=1",
            make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="svd",
                    shrinkage=None,
                    n_components=1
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
            "C=10, kernel=rbf, gamma=scale",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=10,
                    kernel="rbf",
                    gamma="scale"
                )
            )
        ),
        (
            "SVM",
            "C=1, kernel=linear, gamma=scale",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=1,
                    kernel="linear",
                    gamma="scale"
                )
            )
        ),
        (
            "SVM",
            "C=50, kernel=rbf, gamma=auto",
            make_pipeline(
                StandardScaler(),
                svm.SVC(
                    C=50,
                    kernel="rbf",
                    gamma="auto"
                )
            )
        )
    ]

    # =========================
    # 3. 弱分类器 + Adaboost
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

    print("========== NPHA 老年人一年看医生频率分类 ==========")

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
                "数据集": "NPHA",
                "分类算法": method,
                "参数设置": params,
                "训练集分类准确率": train_acc,
                "测试集分类准确率": test_acc
            })

        except Exception as e:
            print(f"{method} 在参数 {params} 下运行失败：{e}")
            print("-" * 60)

    result_df = pd.DataFrame(results)
    result_df.to_csv("result/NPHA_results.csv", index=False, encoding="utf-8-sig")

    print("结果已保存到 result/NPHA_results.csv")


if __name__ == "__main__":
    main()