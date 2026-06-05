import sys, os

sys.path.append(os.pardir)
import numpy as np
from common.functions import softmax, cross_entropy_error
from common.gradient import numerical_gradient


class simpleNet:
    def __init__(self):
        self.W = np.random.randn(2, 3)  # ガウス分布で初期化

    def predict(self, x):
        return np.dot(x, self.W)

    def loss(self, x, t):
        z = self.predict(x)
        y = softmax(z)  # 全体が1になるように
        loss = cross_entropy_error(
            y, t
        )  # 正解の確率を測り、誤差が大きい場合高い数値を出す。

        return loss


net = simpleNet()  # ① 実物（net）を作る
print(net.W)
x = np.array([0.6, 0.9])
p = net.predict(x)
print(p)

print(np.argmax(p))

t = np.array([0, 0, 1])
print(net.loss(x, t))  # ② netのloss関数を呼び出す


def f(W):
    return net.loss(x, t)


dW = numerical_gradient(f, net.W)
print(dW)

# self. がつくもの： そのオブジェクト固有の財産（変数や関数）。オブジェクトが存在する限り、ずっと残る。

# self. がつかないもの： その関数（メソッド）の中で使い捨てる一時的な作業用データ（z や y や loss など）。
