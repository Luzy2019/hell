include(joinpath(@__DIR__, "common.jl"))

function train_gradient_descent(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    history = OptimizationHistory()
    alpha = config.step_size > 0.0 ? config.step_size : default_step_size(x, config.lambda)

    for iter in 1:config.max_iter
        previous_w = copy(w)
        grad = gradient_value(x, y, w, config.lambda)
        w .-= alpha .* grad

        grad_norm = norm(grad)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, objective, w)

        if iter == 1 || iter % 25 == 0
            @printf("iter=%d grad=%.6e step=%.6e objective=%.6e\n", iter, grad_norm, step_norm, objective)
        end
        if grad_norm < config.tol || step_norm < config.tol
            @printf("Gradient descent converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_gradient_descent, "Gradient Descent")
