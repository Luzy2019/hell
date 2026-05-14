using DelimitedFiles
using LinearAlgebra
using Printf
using Random
using Statistics

struct Config
    train_x::String
    train_y::String
    test_x::String
    output::String
    history_output::String
    points_plot::String
    convergence_plot::String
    lambda::Float64
    rho::Float64
    max_iter::Int
    tol::Float64
    step_size::Float64
    batch_size::Int
    sgd_variant::String
    seed::Int
end

mutable struct OptimizationHistory
    iterations::Vector{Int}
    primary_residuals::Vector{Float64}
    secondary_residuals::Vector{Float64}
    objectives::Vector{Float64}
    point_x::Vector{Float64}
    point_y::Vector{Float64}
end

function OptimizationHistory()
    return OptimizationHistory(Int[], Float64[], Float64[], Float64[], Float64[], Float64[])
end

function parse_args(args::Vector{String})::Config
    values = Dict{String, String}()
    i = 1
    while i <= length(args)
        key = args[i]
        if !startswith(key, "--") || i == length(args)
            error("bad argument format: $key")
        end
        values[key] = args[i + 1]
        i += 2
    end

    for key in ["--train-x", "--train-y", "--test-x", "--output"]
        if !haskey(values, key)
            error("missing required argument: $key")
        end
    end

    return Config(
        values["--train-x"],
        values["--train-y"],
        values["--test-x"],
        values["--output"],
        get(values, "--history-output", "optimizer_history.csv"),
        get(values, "--points-plot", "iteration_points.svg"),
        get(values, "--convergence-plot", "convergence_curve.svg"),
        parse(Float64, get(values, "--lambda", "0.01")),
        parse(Float64, get(values, "--rho", "1.0")),
        parse(Int, get(values, "--max-iter", "300")),
        parse(Float64, get(values, "--tol", "1e-4")),
        parse(Float64, get(values, "--step-size", "0.0")),
        parse(Int, get(values, "--batch-size", "256")),
        lowercase(get(values, "--sgd-variant", "adam")),
        parse(Int, get(values, "--seed", "42")),
    )
end

function read_matrix(path::String)::Matrix{Float64}
    data = readdlm(path, ',', Float64)
    if ndims(data) == 1
        return reshape(data, :, 1)
    end
    return Matrix{Float64}(data)
end

function read_labels(path::String)::Vector{Int}
    raw = readdlm(path, ',', Float64)
    return Int.(round.(vec(raw)))
end

# 数学公式：mu_j = (1 / n) * sum_{i=1}^n x_{ij}
# 数学公式：sigma_j = sqrt((1 / n) * sum_{i=1}^n (x_{ij} - mu_j)^2)
# 对训练集和测试集使用同一组参数：z_{ij} = (x_{ij} - mu_j) / sigma_j。
function standardize(train_x::Matrix{Float64}, test_x::Matrix{Float64})
    # 使用训练集每一列特征的均值和标准差作为标准化参数。
    mu = mean(train_x, dims=1)
    sigma = std(train_x, dims=1; corrected=false)
    sigma = map(value -> value == 0.0 ? 1.0 : value, sigma)
    return (train_x .- mu) ./ sigma, (test_x .- mu) ./ sigma
end

# 为特征矩阵添加偏置列，方便模型学习截距项。
# 数学公式：X_bias = [X  1]，因此预测可以写成 y_hat = X_bias * W。
add_bias(x::Matrix{Float64})::Matrix{Float64} = hcat(x, ones(size(x, 1)))

# 将整数类别标签转换为 one-hot 矩阵。
# 数学公式：Y_{ik} = 1(label_i = class_k)，否则 Y_{ik} = 0。
function make_one_hot(labels::Vector{Int})
    classes = sort(unique(labels))
    index = Dict(label => i for (i, label) in enumerate(classes))
    y = zeros(Float64, length(labels), length(classes))
    for (row, label) in enumerate(labels)
        # 当前样本所属类别的位置置为 1，其余类别保持为 0。
        y[row, index[label]] = 1.0
    end
    return y, classes
end

# 岭回归平方损失目标函数。
# 数学公式：f(W) = (1 / 2n) * ||XW - Y||_F^2 + (lambda / 2) * ||W||_F^2。
function objective_value(x::Matrix{Float64}, y::Matrix{Float64}, w::Matrix{Float64}, lambda::Float64)::Float64
    n = size(x, 1)
    # 残差矩阵：R = XW - Y。
    residual = x * w - y
    return 0.5 * sum(abs2, residual) / n + 0.5 * lambda * sum(abs2, w)
end

# 计算目标函数对 W 的梯度。
# 数学公式：grad f(W) = (1 / n) * X' * (XW - Y) + lambda * W。
function gradient_value(x::Matrix{Float64}, y::Matrix{Float64}, w::Matrix{Float64}, lambda::Float64)::Matrix{Float64}
    n = size(x, 1)
    return (x' * (x * w - y)) / n + lambda .* w
end

# 计算二次目标函数的 Hessian 矩阵。
# 数学公式：H = (1 / n) * X'X + lambda * I。
function hessian_matrix(x::Matrix{Float64}, lambda::Float64)::Matrix{Float64}
    d = size(x, 2)
    return (x' * x) / size(x, 1) + lambda * I(d)
end

# 使用 Hessian 谱范数估计安全的默认步长。
# 数学公式：eta = 1 / max(||H||_2, eps)，其中 ||H||_2 是最大奇异值。
function default_step_size(x::Matrix{Float64}, lambda::Float64)::Float64
    h = hessian_matrix(x, lambda)
    return 1.0 / max(opnorm(h), eps(Float64))
end

function record!(
    history::OptimizationHistory,
    iter::Int,
    primary::Float64,
    secondary::Float64,
    objective::Float64,
    w::Matrix{Float64},
)::Nothing
    flat_w = vec(w)
    push!(history.iterations, iter)
    push!(history.primary_residuals, primary)
    push!(history.secondary_residuals, secondary)
    push!(history.objectives, objective)
    push!(history.point_x, flat_w[1])
    push!(history.point_y, length(flat_w) >= 2 ? flat_w[2] : 0.0)
    return nothing
end

function predict(x::Matrix{Float64}, weights::Matrix{Float64}, classes::Vector{Int})::Vector{Int}
    scores = x * weights
    predictions = Vector{Int}(undef, size(scores, 1))
    for row in 1:size(scores, 1)
        predictions[row] = classes[argmax(view(scores, row, :))]
    end
    return predictions
end

function write_predictions(path::String, predictions::Vector{Int})::Nothing
    open(path, "w") do file
        for label in predictions
            println(file, label)
        end
    end
    return nothing
end

function write_history(path::String, history::OptimizationHistory)::Nothing
    open(path, "w") do file
        println(file, "iter,primary_residual,secondary_residual,objective,point_x,point_y")
        for i in eachindex(history.iterations)
            @printf(
                file,
                "%d,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                history.iterations[i],
                history.primary_residuals[i],
                history.secondary_residuals[i],
                history.objectives[i],
                history.point_x[i],
                history.point_y[i],
            )
        end
    end
    return nothing
end

function scaled_value(value::Float64, min_value::Float64, max_value::Float64, low::Float64, high::Float64)
    if isapprox(min_value, max_value)
        return (low + high) / 2
    end
    return low + (value - min_value) / (max_value - min_value) * (high - low)
end

function svg_polyline(xs::Vector{Float64}, ys::Vector{Float64})::String
    return join(["$(round(x; digits=2)),$(round(y; digits=2))" for (x, y) in zip(xs, ys)], " ")
end

function write_points_plot(path::String, history::OptimizationHistory, title::String)::Nothing
    width = 900.0
    height = 620.0
    margin = 70.0
    xs_raw = history.point_x
    ys_raw = history.point_y
    x_min, x_max = extrema(xs_raw)
    y_min, y_max = extrema(ys_raw)
    xs = [scaled_value(x, x_min, x_max, margin, width - margin) for x in xs_raw]
    ys = [height - scaled_value(y, y_min, y_max, margin, height - margin) for y in ys_raw]

    open(path, "w") do file
        println(file, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(file, """<rect width="100%" height="100%" fill="white"/>""")
        println(file, """<text x="$(width / 2)" y="32" text-anchor="middle" font-size="22" font-family="Arial">$title Iteration Points</text>""")
        println(file, """<line x1="$margin" y1="$(height - margin)" x2="$(width - margin)" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<line x1="$margin" y1="$margin" x2="$margin" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<text x="$(width / 2)" y="$(height - 20)" text-anchor="middle" font-size="14" font-family="Arial">first coordinate of weights</text>""")
        println(file, """<text x="22" y="$(height / 2)" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 22 $(height / 2))">second coordinate of weights</text>""")
        println(file, """<polyline points="$(svg_polyline(xs, ys))" fill="none" stroke="#2563eb" stroke-width="2"/>""")
        for i in eachindex(xs)
            radius = i == 1 || i == length(xs) ? 5 : 3
            color = i == 1 ? "#16a34a" : (i == length(xs) ? "#dc2626" : "#2563eb")
            println(file, """<circle cx="$(xs[i])" cy="$(ys[i])" r="$radius" fill="$color"/>""")
        end
        println(file, """<text x="$(margin + 8)" y="$(margin + 18)" font-size="13" font-family="Arial">green=start, red=end</text>""")
        println(file, "</svg>")
    end
    return nothing
end

function write_convergence_plot(path::String, history::OptimizationHistory, title::String)::Nothing
    width = 900.0
    height = 620.0
    margin = 70.0
    iterations = Float64.(history.iterations)
    primary = log10.(max.(history.primary_residuals, eps(Float64)))
    secondary = log10.(max.(history.secondary_residuals, eps(Float64)))
    y_values = vcat(primary, secondary)
    x_min, x_max = extrema(iterations)
    y_min, y_max = extrema(y_values)
    xs = [scaled_value(x, x_min, x_max, margin, width - margin) for x in iterations]
    primary_ys = [height - scaled_value(y, y_min, y_max, margin, height - margin) for y in primary]
    secondary_ys = [height - scaled_value(y, y_min, y_max, margin, height - margin) for y in secondary]

    open(path, "w") do file
        println(file, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(file, """<rect width="100%" height="100%" fill="white"/>""")
        println(file, """<text x="$(width / 2)" y="32" text-anchor="middle" font-size="22" font-family="Arial">$title Convergence Curve</text>""")
        println(file, """<line x1="$margin" y1="$(height - margin)" x2="$(width - margin)" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<line x1="$margin" y1="$margin" x2="$margin" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<text x="$(width / 2)" y="$(height - 20)" text-anchor="middle" font-size="14" font-family="Arial">iteration</text>""")
        println(file, """<text x="22" y="$(height / 2)" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 22 $(height / 2))">log10 metric</text>""")
        println(file, """<polyline points="$(svg_polyline(xs, primary_ys))" fill="none" stroke="#dc2626" stroke-width="2"/>""")
        println(file, """<polyline points="$(svg_polyline(xs, secondary_ys))" fill="none" stroke="#2563eb" stroke-width="2"/>""")
        println(file, """<rect x="$(width - 225)" y="72" width="170" height="58" fill="white" stroke="#ddd"/>""")
        println(file, """<line x1="$(width - 210)" y1="94" x2="$(width - 175)" y2="94" stroke="#dc2626" stroke-width="3"/>""")
        println(file, """<text x="$(width - 165)" y="99" font-size="14" font-family="Arial">primary metric</text>""")
        println(file, """<line x1="$(width - 210)" y1="118" x2="$(width - 175)" y2="118" stroke="#2563eb" stroke-width="3"/>""")
        println(file, """<text x="$(width - 165)" y="123" font-size="14" font-family="Arial">secondary metric</text>""")
        println(file, "</svg>")
    end
    return nothing
end

function run_optimizer(train_function::Function, optimizer_name::String)::Nothing
    config = parse_args(ARGS)
    Random.seed!(config.seed)

    train_x = read_matrix(config.train_x)
    train_labels = read_labels(config.train_y)
    test_x = read_matrix(config.test_x)
    if size(train_x, 1) != length(train_labels)
        error("number of training samples and labels does not match")
    end

    train_x, test_x = standardize(train_x, test_x)
    train_x = add_bias(train_x)
    test_x = add_bias(test_x)
    train_y, classes = make_one_hot(train_labels)

    weights, history = train_function(train_x, train_y, config)
    predictions = predict(test_x, weights, classes)
    write_predictions(config.output, predictions)
    write_history(config.history_output, history)
    write_points_plot(config.points_plot, history, optimizer_name)
    write_convergence_plot(config.convergence_plot, history, optimizer_name)

    @printf("optimizer=%s\n", optimizer_name)
    @printf("wrote %d predictions to %s\n", length(predictions), config.output)
    @printf("wrote optimizer history to %s\n", config.history_output)
    @printf("wrote iteration points plot to %s\n", config.points_plot)
    @printf("wrote convergence plot to %s\n", config.convergence_plot)
    return nothing
end
