include(joinpath(@__DIR__, "common.jl"))

function flattened_objective(x::Matrix{Float64}, y::Matrix{Float64}, z::Vector{Float64}, d::Int, k::Int, lambda::Float64)::Float64
    return objective_value(x, y, reshape(z, d, k), lambda)
end

function flattened_gradient(x::Matrix{Float64}, y::Matrix{Float64}, z::Vector{Float64}, d::Int, k::Int, lambda::Float64)::Vector{Float64}
    return vec(gradient_value(x, y, reshape(z, d, k), lambda))
end

# 拟牛顿法/变尺度法
function train_quasi_newton(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    d = size(x, 2)
    k = size(y, 2)
    m = d * k
    z = zeros(Float64, m)
    inv_hessian = Matrix{Float64}(I, m, m)
    grad = flattened_gradient(x, y, z, d, k, config.lambda)
    history = OptimizationHistory()

    for iter in 1:config.max_iter
        previous_z = copy(z)
        direction = -inv_hessian * grad
        objective = flattened_objective(x, y, z, d, k, config.lambda)
        alpha = 1.0

        while alpha > 1e-8
            candidate = z .+ alpha .* direction
            candidate_objective = flattened_objective(x, y, candidate, d, k, config.lambda)
            if candidate_objective <= objective + 1e-4 * alpha * dot(grad, direction)
                break
            end
            alpha *= 0.5
        end

        z .+= alpha .* direction
        new_grad = flattened_gradient(x, y, z, d, k, config.lambda)
        s = z - previous_z
        q = new_grad - grad
        sq = dot(s, q)
        if sq > 1e-12
            rho = 1.0 / sq
            v = Matrix{Float64}(I, m, m) - rho .* (s * q')
            inv_hessian = v * inv_hessian * v' + rho .* (s * s')
        end
        grad = new_grad

        w = reshape(z, d, k)
        grad_norm = norm(grad)
        step_norm = norm(z - previous_z)
        new_objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, grad_norm, step_norm, new_objective, w)

        if iter == 1 || iter % 10 == 0
            @printf("iter=%d grad=%.6e step=%.6e objective=%.6e\n", iter, grad_norm, step_norm, new_objective)
        end
        if grad_norm < config.tol || step_norm < config.tol
            @printf("BFGS quasi-Newton converged at iter=%d\n", iter)
            break
        end
    end

    return reshape(z, d, k), history
end

run_optimizer(train_quasi_newton, "Quasi-Newton BFGS")
