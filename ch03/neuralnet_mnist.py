import sys, os
import pickle

sys.path.append(os.pardir)
import numpy as np
from dataset.mnist import load_mnist
from PIL import Image
from sigmoid import sigmoid
from softmax_func import softmax


def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(
        normalize=True,  # ➔ マスの中身を 0.0〜1.0 の小数のインクにする
        flatten=True,  # ➔ 縦28×横28の画像を、784マスの1列のテープに分解する
        one_hot_label=False,
    )
    return x_test, t_test


def init_network():
    # 「天才の脳みそファイル」を「バイアスの生データ（b）の読み込み専用（r）」として開くよ！
    with open("sample_weight.pkl", "rb") as f:
        # ピクルス（pickle）を使って、その生データをPythonの辞書型に復元してセットするよ！
        network = pickle.load(f)

    return network


def predict(network, x):
    # 【準備】脳みそから「重み(W)」と「バイアス(b)」を取り出す
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]

    # 【ステップ1】入力層 ➔ 隠れ層1
    # 784マスの入力に重みをかけ、バイアスを足して、シグモイド関数で「0〜1」に変換
    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)

    # 【ステップ2】隠れ層1 ➔ 隠れ層2
    # ステップ1の出力に次の重みとバイアスをかけ、またシグモイド関数に通す
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)

    # 【ステップ3】隠れ層2 ➔ 出力層（最終結果）
    # 最後の重みとバイアスをかけ、ソフトマックス関数で「合計1.0(100%)の確率」に変換
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)

    # 10個の確率が入ったリスト（例: 5の確率が一番高いデータなど）を返す
    return y


# パッチなしバージョン
x, t = get_data()
network = init_network()

accuracy_cnt = 0
for i in range(len(x)):
    y = predict(network, x[i])
    p = np.argmax(y)  # 最も確率の高い要素のインデックスを取得
    if p == t[i]:
        accuracy_cnt += 1

print("Accuracy:" + str(float(accuracy_cnt) / len(x)))

# パッチありバージョン
x, t = get_data()
network = init_network()

batch_size = 100  # バッチの数
accuracy_cnt = 0

for i in range(
    0, len(x), batch_size
):  # range(start, end, step)=startからendまでstepの幅で表示する．
    x_batch = x[
        i : i + batch_size
    ]  # iからi+batch_sizeまで取り出してAIに渡す．→batch_sizeの分ごとにまとめて計算するので早い
    y_batch = predict(network, x_batch)
    p = np.argmax(
        y_batch, axis=1
    )  # AIが出した100枚分の確率データから、1番高い数字を100個抜き出して「AIの回答リスト」を作る。

    accuracy_cnt += np.sum(
        p == t[i : i + batch_size]
    )  # 本物の正解リストと重ね合わせて、「True（正解）」の数をカウントして合計点に加算する。


print("Accuracy:" + str(float(accuracy_cnt) / len(x)))
