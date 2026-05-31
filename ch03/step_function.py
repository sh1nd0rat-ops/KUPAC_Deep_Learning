import numpy as np


def step_function(x):
    y = x > 0
    return y.astype(np.int)


# これでは一次元の実数のみしか扱えない．
# 例えば[0,1,1]のような戻り値を出すことができない．そこでuseful_function_Numpyを参照
