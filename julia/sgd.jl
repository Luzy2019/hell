include(joinpath(@__DIR__, "common.jl"))

function minibatch_gradient(
    x::Matrix{Float64},
    y::Matrix{Float64},
    w::Matrix{Float64},
    rows::Vector{Int},
    lambda::Float64,
)::Matrix{Float64}
    xb = x[rows, :]
    yb = y[rows, :]
    return (xb' * (xb * w - yb)) / length(rows) + lambda .* w
end

function train_sgd(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    n = size(x, 1)
    w = zeros(Float64, size(x, 2), size(y, 2))
    history = OptimizationHistory()
    alpha = config.step_size > 0.0 ? config.step_size : 0.01
    batch_size = min(config.batch_size, n)
    velocity = zeros(Float64, size(w))
    accumulator = zeros(Float64, size(w))
    second_moment = zeros(Float64, size(w))
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    for iter in 1:config.max_iter
        previous_w = copy(w)
        rows = randperm(n)[1:batch_size]
        grad = minibatch_gradient(x, y, w, rows, config.lambda)
        effective_alpha = alpha / sqrt(iter)

        if config.sgd_variant == "momentum"
            velocity .= beta1 .* velocity .+ grad
            w .-= effective_alpha .* velocity
        elseif config.sgd_variant == "adagrad"
            accumulator .+= grad .^ 2
            w .-= alpha .* grad ./ (sqrt.(accumulator) .+ epsilon)
        elseif config.sgd_variant == "rmsprop"
            accumulator .= 0.9 .* accumulator .+ 0.1 .* (grad .^ 2)
            w .-= alpha .* grad ./ (sqrt.(accumulator) .+ epsilon)
        elseif config.sgd_variant == "adam"
            velocity .= beta1 .* velocity .+ (1 - beta1) .* grad
            second_moment .= beta2 .* second_moment .+ (1 - beta2) .* (grad .^ 2)
            m_hat = velocity ./ (1 - beta1^iter)
            v_hat = second_moment ./ (1 - beta2^iter)
            w .-= alpha .* m_hat ./ (sqrt.(v_hat) .+ epsilon)
        else
            w .-= effective_alpha .* grad
        end

        full_grad = gradient_value(x, y, w, config.lambda)
        grad_norm = norm(full_grad)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, objective, w)

        if iter == 1 || iter % 25 == 0
            @printf(
                "iter=%d variant=%s grad=%.6e step=%.6e objective=%.6e\n",
                iter,
                config.sgd_variant,
                grad_norm,
                step_norm,
                objective,
            )
        end
        if grad_norm < config.tol || step_norm < config.tol
            @printf("SGD variant converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_sgd, "SGD $(uppercase(parse_args(ARGS).sgd_variant))")
