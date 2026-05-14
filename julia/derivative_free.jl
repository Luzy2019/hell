include(joinpath(@__DIR__, "common.jl"))

function train_derivative_free(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    # 从零模型开始，并追踪目前为止找到的最优目标值
    w = zeros(Float64, size(x, 2), size(y, 2))   # 初始化参数w为零矩阵
    history = OptimizationHistory()              # 优化历史记录，用于后期分析
    step = config.step_size > 0.0 ? config.step_size : 0.1   # 初始步长，若未指定则为0.1
    best_objective = objective_value(x, y, w, config.lambda) # 目标函数初始值
    coordinate_count = length(vec(w))           # 参数总维数（一维化后）

    for iter in 1:config.max_iter
        previous_w = copy(w)                    # 保留上一步的参数，用于后续步长计算
        flat_w = vec(w)                         # 将参数展平成一维数组
        # 依次遍历每个坐标（参数），每轮只更新一个参数（坐标轴搜索）
        coordinate = mod1(iter, coordinate_count) # 当前要更新的参数索引，mod1保证范围在1~坐标个数
        accepted = false                        # 标记本轮是否有改善

        for direction in (1.0, -1.0)            # 尝试正方向和负方向
            candidate = copy(flat_w)   
            candidate[coordinate] += direction * step  # 沿当前坐标尝试步进
            candidate_w = reshape(candidate, size(w))  # 恢复为原来的矩阵形状
            candidate_objective = objective_value(x, y, candidate_w, config.lambda) # 计算目标值
            # 若目标值改善，则接受本次更新
            if candidate_objective < best_objective
                w .= candidate_w
                best_objective = candidate_objective
                accepted = true
                break                           # 有改进即可退出方向循环
            end
        end

        # 若全坐标遍历一轮都没有提升，则步长缩小一半
        if !accepted && coordinate == coordinate_count
            step *= 0.5
        end

        # 记录指标信息，便于训练结束后分析收敛过程
        grad_norm = norm(gradient_value(x, y, w, config.lambda)) # 梯度模长
        step_norm = norm(w - previous_w)                         # 本轮参数更新量
        record!(history, iter, grad_norm, step_norm, best_objective, w)

        if iter == 1 || iter % 25 == 0
            # 每25次打印当前迭代信息
            @printf("iter=%d coordinate=%d search_step=%.3e grad=%.6e move=%.6e objective=%.6e\n", iter, coordinate, step, grad_norm, step_norm, best_objective)
        end
        # 若梯度模或步长皆足够小则停止优化
        if grad_norm < config.tol || step < config.tol
            @printf("Derivative-free coordinate search converged at iter=%d\n", iter)
            break
        end
    end

    return w, history   # 返回最优参数和优化历史
end

run_optimizer(train_derivative_free, "Derivative-Free Search")
