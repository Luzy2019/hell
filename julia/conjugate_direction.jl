include(joinpath(@__DIR__, "common.jl"))

function h_inner(a::Vector{Float64}, b::Vector{Float64}, h_full::Matrix{Float64})::Float64
    return dot(a, h_full * b)
end

function build_conjugate_directions(h_full::Matrix{Float64})::Vector{Vector{Float64}}
    m = size(h_full, 1)
    directions = Vector{Vector{Float64}}()
    for i in 1:m
        p = zeros(Float64, m)
        p[i] = 1.0
        for q in directions
            denom = max(h_inner(q, q, h_full), eps(Float64))
            p .-= (h_inner(p, q, h_full) / denom) .* q
        end
        if norm(p) > sqrt(eps(Float64))
            push!(directions, p)
        end
    end
    return directions
end

function train_conjugate_direction(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    d = size(x, 2)
    k = size(y, 2)
    h = hessian_matrix(x, config.lambda)
    h_full = kron(Matrix{Float64}(I, k, k), h)
    b = vec((x' * y) / size(x, 1))
    z = zeros(Float64, d * k)
    directions = build_conjugate_directions(h_full)
    history = OptimizationHistory()

    for iter in 1:config.max_iter
        previous_z = copy(z)
        p = directions[mod1(iter, length(directions))]
        residual = b - h_full * z
        alpha = dot(residual, p) / max(h_inner(p, p, h_full), eps(Float64))
        z .+= alpha .* p

        w = reshape(z, d, k)
        residual_norm = norm(b - h_full * z)
        step_norm = norm(z - previous_z)
        objective = objective_value(x, y, w, config.lambda)
        record!(history, iter, residual_norm, step_norm, objective, w)

        if iter == 1 || iter % 25 == 0
            @printf("iter=%d direction_residual=%.6e step=%.6e objective=%.6e\n", iter, residual_norm, step_norm, objective)
        end
        if residual_norm < config.tol || step_norm < config.tol
            @printf("Conjugate direction method converged at iter=%d\n", iter)
            break
        end
    end

    return reshape(z, d, k), history
end

run_optimizer(train_conjugate_direction, "Conjugate Direction")
