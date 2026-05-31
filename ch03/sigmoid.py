import numpy as np
import matplotlib.pylab as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# x = np.array([-1.0, 1.0, 2.0])
# print(sigmoid(x))
# t = np.array([1.0, 2.0, 3.0])
# print(1.0 + t)
# print(1.0 / t)
# ブロードキャストの機能により、足りない分を補完してくれるので、Numpy配列の各要素同士で計算することができる。よってsigmoid関数も上の定義でうまくいく！

# シグモイド関数をプロットしてみる
# x = np.arange(-5.0, 5.0, 0.1)
# y = sigmoid(x)
# plt.plot(x, y)
# plt.ylim(-0.1, 1.1)
# plt.show()

# シグモイド関数とステップ関数の比較
# シグモイド関数の方が連続的に表現できる
