include(joinpath(@__DIR__, "common.jl"))

function train_newton(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    h = hessian_matrix(x, config.lambda)
    factorized_h = cholesky(Symmetric(h))
    history = OptimizationHistory()

    for iter in 1:config.max_iter
        previous_w = copy(w)
        grad = gradient_value(x, y, w, config.lambda)
        direction = -(factorized_h \ grad)
        w .+= direction

        new_grad = gradient_value(x, y, w, config.lambda)
        grad_norm = norm(new_grad)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, objective, w)

        @printf("iter=%d grad=%.6e step=%.6e objective=%.6e\n", iter, grad_norm, step_norm, objective)
        if grad_norm < config.tol || step_norm < config.tol
            @printf("Newton method converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_newton, "Newton")
