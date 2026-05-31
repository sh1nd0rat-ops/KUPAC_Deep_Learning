import numpy as np

x = np.array([-1.0, 1.0, 2.0])
print(x)
y = x > 0  # yはブーリアン(真偽)の配列
print(y)
# 望む配列はint型の関数
y = y.astype(int)  # int型にするとTRUE1→，FALSE→0に変換
print(y)
