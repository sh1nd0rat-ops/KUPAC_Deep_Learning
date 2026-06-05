import numpy as np


# # 悪い実装例
# def numerical_diff(f, x):
#     h = 1e-50
#     return (f(x + h) - f(x)) / h


# print(np.float32(1e-50))  # 0.0
# float32とは32ビットの浮動小数点数→1e-4くらいにするとちょうどよいよ
# x+hとxの間の傾きの平均だから厳密には一致しない→x+hとx-hの間の傾きを考えた方がまだ改善されるよ(中央差分)


def numerical_diff(f, x):
    h = 1e-4  # 0.0001
    return (f(x + h) - f(x - h)) / (2 * h)


# ここで行っているように、微小な差分によって微分を求めることを数値微分（numerical differentiation）と言います。一方、数式の展開によって微分を求めることは、解析的（analytic）という言葉を用いて、たとえば、「解析的に解く」とか「解析的に微分を求める」などと言います。
