include(joinpath(@__DIR__, "common.jl"))

function krylov_cg_solve(h::Matrix{Float64}, b::Matrix{Float64}, max_inner::Int, tol::Float64)
    x_sol = zeros(Float64, size(b))
    r = b - h * x_sol
    p = copy(r)
    rs_old = sum(abs2, r)

    for _ in 1:max_inner
        hp = h * p
        alpha = rs_old / max(sum(p .* hp), eps(Float64))
        x_sol .+= alpha .* p
        r .-= alpha .* hp
        rs_new = sum(abs2, r)
        if sqrt(rs_new) < tol
            break
        end
        p .= r .+ (rs_new / max(rs_old, eps(Float64))) .* p
        rs_old = rs_new
    end

    return x_sol, sqrt(sum(abs2, r))
end

function train_krylov(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    h = hessian_matrix(x, config.lambda)
    history = OptimizationHistory()
    max_inner = min(size(h, 1), max(3, config.batch_size))

    for iter in 1:config.max_iter
        previous_w = copy(w)
        grad = gradient_value(x, y, w, config.lambda)
        direction, linear_residual = krylov_cg_solve(h, -grad, max_inner, config.tol * 0.1)
        w .+= direction

        new_grad = gradient_value(x, y, w, config.lambda)
        grad_norm = norm(new_grad)
        step_norm = norm(w - previous_w)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, linear_residual, objective, w)

        @printf("iter=%d krylov_linear_residual=%.6e grad=%.6e step=%.6e objective=%.6e\n", iter, linear_residual, grad_norm, step_norm, objective)
        if grad_norm < config.tol || step_norm < config.tol
            @printf("Krylov subspace method converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_krylov, "Krylov Subspace CG")
