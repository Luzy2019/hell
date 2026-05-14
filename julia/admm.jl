using DelimitedFiles
using LinearAlgebra
using Printf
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
end

function parse_args(args::Vector{String})::Config
    values = Dict{String, String}()
    i = 1
    while i <= length(args)
        key = args[i]
        if !startswith(key, "--") || i == length(args)
            error("参数格式错误: $key")
        end
        values[key] = args[i + 1]
        i += 2
    end

    required = ["--train-x", "--train-y", "--test-x", "--output"]
    for key in required
        if !haskey(values, key)
            error("缺少必要参数: $key")
        end
    end

    return Config(
        values["--train-x"],
        values["--train-y"],
        values["--test-x"],
        values["--output"],
        get(values, "--history-output", "admm_history.csv"),
        get(values, "--points-plot", "iteration_points.svg"),
        get(values, "--convergence-plot", "convergence_curve.svg"),
        parse(Float64, get(values, "--lambda", "0.01")),
        parse(Float64, get(values, "--rho", "1.0")),
        parse(Int, get(values, "--max-iter", "300")),
        parse(Float64, get(values, "--tol", "1e-4")),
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

function standardize(train_x::Matrix{Float64}, test_x::Matrix{Float64})
    mu = mean(train_x, dims=1)
    sigma = std(train_x, dims=1; corrected=false)
    sigma = map(value -> value == 0.0 ? 1.0 : value, sigma)
    return (train_x .- mu) ./ sigma, (test_x .- mu) ./ sigma
end

function add_bias(x::Matrix{Float64})::Matrix{Float64}
    return hcat(x, ones(size(x, 1)))
end

function make_one_hot(labels::Vector{Int})
    classes = sort(unique(labels))
    index = Dict(label => i for (i, label) in enumerate(classes))
    y = zeros(Float64, length(labels), length(classes))
    for (row, label) in enumerate(labels)
        y[row, index[label]] = 1.0
    end
    return y, classes
end

function objective_value(
    x::Matrix{Float64},
    y::Matrix{Float64},
    weights::Matrix{Float64},
    lambda::Float64,
)::Float64
    n = size(x, 1)
    residual = x * weights - y
    return 0.5 * sum(abs2, residual) / n + 0.5 * lambda * sum(abs2, weights)
end

"""
Solve multi-class ridge regression with ADMM:

    min_W,Z 1/(2n) * ||XW - Y||_F^2 + lambda/2 * ||Z||_F^2
    s.t.    W = Z

The final class is the label whose linear score is largest.
"""
function train_admm(
    x::Matrix{Float64},
    y::Matrix{Float64};
    lambda::Float64,
    rho::Float64,
    max_iter::Int,
    tol::Float64,
)
    n, d = size(x)
    k = size(y, 2)

    w = zeros(Float64, d, k)
    z = zeros(Float64, d, k)
    u = zeros(Float64, d, k)

    lhs = Symmetric((x' * x) / n + rho * I(d)) # 对称矩阵
    rhs_data = (x' * y) / n
    factorized_lhs = cholesky(lhs) # 对对称矩阵进行 Cholesky 分解

    iterations = Int[]
    primal_residuals = Float64[]
    dual_residuals = Float64[]
    objectives = Float64[]
    point_x = Float64[]
    point_y = Float64[]

    for iter in 1:max_iter
        previous_z = copy(z)

        w = factorized_lhs \ (rhs_data + rho .* (z .- u))
        z = (rho / (lambda + rho)) .* (w .+ u)
        u .+= w .- z

        primal_residual = norm(w - z)
        dual_residual = rho * norm(z - previous_z)
        objective = objective_value(x, y, z, lambda)

        push!(iterations, iter)
        push!(primal_residuals, primal_residual)
        push!(dual_residuals, dual_residual)
        push!(objectives, objective)

        flat_z = vec(z)
        push!(point_x, flat_z[1])
        push!(point_y, length(flat_z) >= 2 ? flat_z[2] : 0.0)

        if iter == 1 || iter % 25 == 0
            @printf(
                "iter=%d primal=%.6e dual=%.6e objective=%.6e\n",
                iter,
                primal_residual,
                dual_residual,
                objective,
            )
        end

        if primal_residual < tol && dual_residual < tol
            @printf("ADMM converged at iter=%d\n", iter)
            break
        end
    end

    history = (
        iterations=iterations,
        primal_residuals=primal_residuals,
        dual_residuals=dual_residuals,
        objectives=objectives,
        point_x=point_x,
        point_y=point_y,
    )
    return z, history
end

function predict(x::Matrix{Float64}, weights::Matrix{Float64}, classes::Vector{Int})::Vector{Int}
    scores = x * weights
    predictions = Vector{Int}(undef, size(scores, 1))
    for row in 1:size(scores, 1)
        class_index = argmax(view(scores, row, :))
        predictions[row] = classes[class_index]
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

function write_history(path::String, history)::Nothing
    open(path, "w") do file
        println(file, "iter,primal_residual,dual_residual,objective,point_x,point_y")
        for i in eachindex(history.iterations)
            @printf(
                file,
                "%d,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                history.iterations[i],
                history.primal_residuals[i],
                history.dual_residuals[i],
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

function write_points_plot(path::String, history)::Nothing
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
        println(file, """<text x="$(width / 2)" y="32" text-anchor="middle" font-size="22" font-family="Arial">ADMM Iteration Points</text>""")
        println(file, """<line x1="$margin" y1="$(height - margin)" x2="$(width - margin)" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<line x1="$margin" y1="$margin" x2="$margin" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<text x="$(width / 2)" y="$(height - 20)" text-anchor="middle" font-size="14" font-family="Arial">first coordinate of Z</text>""")
        println(file, """<text x="22" y="$(height / 2)" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 22 $(height / 2))">second coordinate of Z</text>""")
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

function write_convergence_plot(path::String, history)::Nothing
    width = 900.0
    height = 620.0
    margin = 70.0

    iterations = Float64.(history.iterations)
    primal = log10.(max.(history.primal_residuals, eps(Float64)))
    dual = log10.(max.(history.dual_residuals, eps(Float64)))
    y_values = vcat(primal, dual)

    x_min, x_max = extrema(iterations)
    y_min, y_max = extrema(y_values)
    xs = [scaled_value(x, x_min, x_max, margin, width - margin) for x in iterations]
    primal_ys = [height - scaled_value(y, y_min, y_max, margin, height - margin) for y in primal]
    dual_ys = [height - scaled_value(y, y_min, y_max, margin, height - margin) for y in dual]

    open(path, "w") do file
        println(file, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(file, """<rect width="100%" height="100%" fill="white"/>""")
        println(file, """<text x="$(width / 2)" y="32" text-anchor="middle" font-size="22" font-family="Arial">ADMM Convergence Curve</text>""")
        println(file, """<line x1="$margin" y1="$(height - margin)" x2="$(width - margin)" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<line x1="$margin" y1="$margin" x2="$margin" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<text x="$(width / 2)" y="$(height - 20)" text-anchor="middle" font-size="14" font-family="Arial">iteration</text>""")
        println(file, """<text x="22" y="$(height / 2)" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 22 $(height / 2))">log10 residual</text>""")
        println(file, """<polyline points="$(svg_polyline(xs, primal_ys))" fill="none" stroke="#dc2626" stroke-width="2"/>""")
        println(file, """<polyline points="$(svg_polyline(xs, dual_ys))" fill="none" stroke="#2563eb" stroke-width="2"/>""")
        println(file, """<rect x="$(width - 225)" y="72" width="170" height="58" fill="white" stroke="#ddd"/>""")
        println(file, """<line x1="$(width - 210)" y1="94" x2="$(width - 175)" y2="94" stroke="#dc2626" stroke-width="3"/>""")
        println(file, """<text x="$(width - 165)" y="99" font-size="14" font-family="Arial">primal residual</text>""")
        println(file, """<line x1="$(width - 210)" y1="118" x2="$(width - 175)" y2="118" stroke="#2563eb" stroke-width="3"/>""")
        println(file, """<text x="$(width - 165)" y="123" font-size="14" font-family="Arial">dual residual</text>""")
        println(file, "</svg>")
    end
    return nothing
end

function main()::Nothing
    config = parse_args(ARGS)

    train_x = read_matrix(config.train_x)
    train_labels = read_labels(config.train_y)
    test_x = read_matrix(config.test_x)

    if size(train_x, 1) != length(train_labels)
        error("训练样本数量与训练标签数量不一致")
    end

    train_x, test_x = standardize(train_x, test_x)
    train_x = add_bias(train_x)
    test_x = add_bias(test_x)

    train_y, classes = make_one_hot(train_labels)
    weights, history = train_admm(
        train_x,
        train_y;
        lambda=config.lambda,
        rho=config.rho,
        max_iter=config.max_iter,
        tol=config.tol,
    )

    predictions = predict(test_x, weights, classes)
    write_predictions(config.output, predictions)
    write_history(config.history_output, history)
    write_points_plot(config.points_plot, history)
    write_convergence_plot(config.convergence_plot, history)
    @printf("wrote %d predictions to %s\n", length(predictions), config.output)
    @printf("wrote ADMM history to %s\n", config.history_output)
    @printf("wrote iteration points plot to %s\n", config.points_plot)
    @printf("wrote convergence plot to %s\n", config.convergence_plot)
    return nothing
end

main()