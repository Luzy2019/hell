include(joinpath(@__DIR__, "common.jl"))

function l1_objective(x::Matrix{Float64}, y::Matrix{Float64}, w::Matrix{Float64}, lambda::Float64)::Float64
    n = size(x, 1)
    residual = x * w - y
    return 0.5 * sum(abs2, residual) / n + lambda * sum(abs.(w))
end

function train_subgradient_descent(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    history = OptimizationHistory()
    base_alpha = config.step_size > 0.0 ? config.step_size : default_step_size(x, 0.0)

    for iter in 1:config.max_iter
        previous_w = copy(w)
        smooth_grad = (x' * (x * w - y)) / size(x, 1)
        subgrad = smooth_grad .+ config.lambda .* sign.(w)
        alpha = base_alpha / sqrt(iter)
        w .-= alpha .* subgrad

        subgrad_norm = norm(subgrad)
        step_norm = norm(w - previous_w)
        objective = l1_objective(x, y, w, config.lambda)
        record!(history, iter, subgrad_norm, step_norm, objective, w)

        if iter == 1 || iter % 25 == 0
            @printf("iter=%d subgrad=%.6e step=%.6e objective=%.6e\n", iter, subgrad_norm, step_norm, objective)
        end
        if subgrad_norm < config.tol || step_norm < config.tol
            @printf("Subgradient descent converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_subgradient_descent, "Subgradient Descent")
