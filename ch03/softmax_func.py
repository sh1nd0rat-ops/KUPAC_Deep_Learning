import numpy as np


# def softmax(a):
#     exp_a = np.exp(a)
#     sum_exp_a = np.sum(exp_a)  # 指数関数の和
#     y = exp_a / sum_exp_a
#     return y


# print(np.exp(1000)) 大きすぎるとinfが帰ってきてしまう
# →分母分子のaに何かを足してa+cとしてもおなじこと(式で示せる)

# a = np.array([1010, 1000, 990])
# b = np.exp(a) / np.sum(np.exp(a))
# print(b)  # 正しく計算されない(numは不定)

# c = np.max(a)
# d = np.exp(a - c) / np.sum(np.exp(a - c))
# print(d)


def softmax(a):
    c = np.max(a)
    exp_a = np.exp(a - c)
    sum_exp_a = np.sum(exp_a)  # 指数関数の和
    y = exp_a / sum_exp_a
    return y


# a = np.array([0.3, 2.9, 4.0])
# y = softmax(a)
# print(y)
# #[0.01821127 0.24519181 0.73659691] 確率として考えられる．
# print(np.sum(y))
# #1.0 総和が1，つまり確率
