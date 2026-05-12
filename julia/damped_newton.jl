include(joinpath(@__DIR__, "common.jl"))

function train_damped_newton(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    h = hessian_matrix(x, config.lambda)
    factorized_h = cholesky(Symmetric(h))
    history = OptimizationHistory()

    for iter in 1:config.max_iter
        previous_w = copy(w)
        grad = gradient_value(x, y, w, config.lambda)
        direction = -(factorized_h \ grad)
        objective = objective_value(x, y, w, config.lambda)
        alpha = 1.0

        while alpha > 1e-8
            candidate = w .+ alpha .* direction
            candidate_objective = objective_value(x, y, candidate, config.lambda)
            if candidate_objective <= objective + 1e-4 * alpha * sum(grad .* direction)
                break
            end
            alpha *= 0.5
        end

        w .+= alpha .* direction
        new_grad = gradient_value(x, y, w, config.lambda)
        grad_norm = norm(new_grad)
        step_norm = norm(w - previous_w)
        new_objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, new_objective, w)

        @printf("iter=%d alpha=%.3e grad=%.6e step=%.6e objective=%.6e\n", iter, alpha, grad_norm, step_norm, new_objective)
        if grad_norm < config.tol || step_norm < config.tol
            @printf("Damped Newton method converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_damped_newton, "Damped Newton")
