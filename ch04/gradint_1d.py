import numpy as np
import matplotlib.pylab as plt
from numerical_differentiation import numerical_diff


def function_1(x):
    return 0.01 * x**2 + 0.1 * x


# x = np.arange(0.0, 20.0, 0.1)
# y = function_1(x)
# plt.xlabel("x")
# plt.ylabel("f(x)")
# plt.plot(x, y)
# plt.show()


print(numerical_diff(function_1, 5))
print(numerical_diff(function_1, 10))


def function_2(x):
    return x[0] ** 2 + x[1] ** 2  # またはreturn np.sum(x**2)でも可


# 偏微分
# 問1：x0＝3、x1＝4のときのx0に対する偏微分\frac{\partial f}{\partial {x_0}}を求めよ。
def function_tmp1(x0):
    return x0 * x0 + 4.0**2.0  # 6.00000000000378


print(numerical_diff(function_tmp1, 3.0))


# 勾配
def numerical_gradient(f, x):  # xはnumpy配列、各成分を並べている
    h = 1e-4
    grad = np.zeros_like(x)  # xと同じ形状ですべて０の配列を生成

    for idx in range(x.size):
        tmp_val = x[idx]
        # f(x+h)の計算
        x[idx] = tmp_val + h
        fxh1 = f(x)

        # f(x-h)の計算
        x[idx] = tmp_val - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2 * h)
        x[idx] = (
            tmp_val  # 値を元に戻す ← fによっては、x_0*x_1となって、前の値が後半の偏微分の値に影響を及ぼす可能性があるため。
        )

    return grad
