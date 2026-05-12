include(joinpath(@__DIR__, "common.jl"))

function train_cubic_regularized_newton(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    h = hessian_matrix(x, config.lambda)
    history = OptimizationHistory()
    sigma = max(config.rho, 1e-6)

    for iter in 1:config.max_iter
        previous_w = copy(w)
        grad = gradient_value(x, y, w, config.lambda)
        regularized_h = h + sigma * max(norm(grad), 1e-8) * I(size(h, 1))
        direction = -(cholesky(Symmetric(regularized_h)) \ grad)
        w .+= direction

        new_grad = gradient_value(x, y, w, config.lambda)
        grad_norm = norm(new_grad)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, objective, w)

        if iter == 1 || iter % 10 == 0
            @printf("iter=%d sigma=%.3e grad=%.6e step=%.6e objective=%.6e\n", iter, sigma, grad_norm, step_norm, objective)
        end
        if grad_norm < config.tol || step_norm < config.tol
            @printf("Cubic regularized Newton method converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_cubic_regularized_newton, "Cubic Regularized Newton")
