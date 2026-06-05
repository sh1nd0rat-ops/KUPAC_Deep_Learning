import numpy as np
from gradint_1d import numerical_gradient
from gradint_1d import function_2


def gradient_descent(f, init_x, lr=0.01, step_num=100):  # lrはlearning gate
    x = init_x

    for i in range(step_num):
        grad = numerical_gradient(f, x)
        x -= lr * grad

    return x


init_x = np.array([-3.0, 4.0])
print(gradient_descent(function_2, init_x=init_x, lr=0.1, step_num=100))

# 学習率が大きすぎる例：lr=10.0
init_x = np.array([-3.0, 4.0])
print(gradient_descent(function_2, init_x=init_x, lr=10.0, step_num=100))
# array([ -2.58983747e+13,  -1.29524862e+12])

# 学習率が小さすぎる例：lr=1e-10
init_x = np.array([-3.0, 4.0])
print(gradient_descent(function_2, init_x=init_x, lr=1e-10, step_num=100))
# array([-2.99999994,  3.99999992])
