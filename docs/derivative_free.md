这里把 w 展平成一维数组，是为了把“矩阵里的所有参数”统一看成一串坐标，方便做坐标搜索。

比如 w 原来是一个 2 x 3 矩阵：

w = [
    0.1  0.2  0.3
    0.4  0.5  0.6
]
vec(w) 会把它展开成一维向量：

flat_w = [0.1, 0.4, 0.2, 0.5, 0.3, 0.6]
注意 Julia 按列展开，所以顺序是先第一列，再第二列，再第三列。

coordinate 表示当前要尝试修改第几个参数：

coordinate = mod1(iter, coordinate_count)
如果 coordinate = 3，那么：

candidate[coordinate]
就是 candidate 这个一维参数向量里的第 3 个元素，也就是某一个具体的模型参数。

这一行：

candidate[coordinate] += direction * step
意思是：只改当前这个参数，其他参数不动。

举例：

candidate = [0.1, 0.4, 0.2, 0.5, 0.3, 0.6]
coordinate = 3
step = 0.1
direction = 1.0
执行后：

candidate[3] += 1.0 * 0.1
结果：

candidate = [0.1, 0.4, 0.3, 0.5, 0.3, 0.6]
如果正方向没有让目标函数变小，就再试负方向：

direction = -1.0
candidate[3] += -1.0 * 0.1
也就是把第 3 个参数减小一点。

所以 direction 不是一维数组，它只是一个标量，取值只有两个：

1.0   # 往正方向试一步
-1.0  # 往负方向试一步
整体逻辑就是：

把参数矩阵 w 展平成一维，得到所有可调参数。
每次只选一个参数 coordinate。
先试着让它增加 step。
如果目标函数没变好，再试着让它减少 step。
如果变好了，就用 reshape(candidate, size(w)) 变回矩阵形状，再更新 w。
这就是“坐标搜索”：一次只沿一个坐标轴移动。