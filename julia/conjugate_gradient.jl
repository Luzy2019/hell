include(joinpath(@__DIR__, "common.jl"))

function train_conjugate_gradient(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    h = hessian_matrix(x, config.lambda)
    b = (x' * y) / size(x, 1)
    w = zeros(Float64, size(b))
    r = b - h * w
    p = copy(r)
    history = OptimizationHistory()
    rs_old = sum(abs2, r)

    for iter in 1:config.max_iter
        previous_w = copy(w)
        hp = h * p
        alpha = rs_old / max(sum(p .* hp), eps(Float64))
        w .+= alpha .* p
        r .-= alpha .* hp
        rs_new = sum(abs2, r)
        residual_norm = sqrt(rs_new)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, residual_norm, step_norm, objective, w)

        if iter == 1 || iter % 10 == 0
            @printf("iter=%d linear_residual=%.6e step=%.6e objective=%.6e\n", iter, residual_norm, step_norm, objective)
        end
        if residual_norm < config.tol || step_norm < config.tol
            @printf("Conjugate gradient converged at iter=%d\n", iter)
            break
        end

        beta = rs_new / max(rs_old, eps(Float64))
        p .= r .+ beta .* p
        rs_old = rs_new
    end

    return w, history
end

run_optimizer(train_conjugate_gradient, "Conjugate Gradient")
