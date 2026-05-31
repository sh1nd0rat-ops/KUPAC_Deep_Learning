import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
print(x)
print(type(x))
print(x + y)
print(x - y)
print(x * y)
print(x / y)
# これらの計算は要素数が異なるとエラーをはく

print(x / 2.0)
A = np.array([[1, 2], [3, 4]])
B = np.array([[3, 0], [0, 6]])
print(A + B)
print(A * B)
print(A.shape)
print(A.dtype)

A = np.array([[1, 2], [3, 4]])
B = np.array([10, 20])
print(A + B)
print(A * B)
# 勝手に一次元配列であるBが二次元配列Aと同じ形状になるように変形される．

X = np.array([[51, 55], [14, 19], [0, 4]])
for row in X:
    print(row)

X = X.flatten()
print(X)
print(X[np.array([0, 2, 4])])

print(X[X > 15])
