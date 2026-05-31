import numpy as np


def AND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.7
    tmp = np.sum(w * x) + b  # 要素を足し合わせる
    if tmp <= 0:
        return 0
    else:
        return 1


# 重みは入力信号への重要度をコントロールするパラメータとして機能しますが、バイアスは発火のしやすさ——出力信号が1を出力する度合い——を調整するパラメータとして機能します。
