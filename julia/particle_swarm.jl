include(joinpath(@__DIR__, "common.jl"))

function vector_objective(
    x::Matrix{Float64},
    y::Matrix{Float64},
    z::Vector{Float64},
    d::Int,
    k::Int,
    lambda::Float64,
)::Float64
    return objective_value(x, y, reshape(z, d, k), lambda)
end

function train_particle_swarm(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    d = size(x, 2)
    k = size(y, 2)
    dimension = d * k
    population_size = min(max(config.batch_size, 10), 40)
    init_scale = config.step_size > 0.0 ? config.step_size : 0.1

    positions = [init_scale .* randn(dimension) for _ in 1:population_size]
    velocities = [zeros(Float64, dimension) for _ in 1:population_size]
    personal_best = deepcopy(positions)
    personal_best_scores = [
        vector_objective(x, y, z, d, k, config.lambda) for z in personal_best
    ]
    best_index = argmin(personal_best_scores)
    global_best = copy(personal_best[best_index])
    global_best_score = personal_best_scores[best_index]
    history = OptimizationHistory()

    inertia = 0.72
    cognitive_weight = 1.49
    social_weight = 1.49

    for iter in 1:config.max_iter
        previous_best = copy(global_best)

        for i in 1:population_size
            r1 = rand(dimension)
            r2 = rand(dimension)
            velocities[i] .= inertia .* velocities[i] .+
                             cognitive_weight .* r1 .* (personal_best[i] .- positions[i]) .+
                             social_weight .* r2 .* (global_best .- positions[i])
            positions[i] .+= velocities[i]

            score = vector_objective(x, y, positions[i], d, k, config.lambda)
            if score < personal_best_scores[i]
                personal_best[i] .= positions[i]
                personal_best_scores[i] = score
                if score < global_best_score
                    global_best .= positions[i]
                    global_best_score = score
                end
            end
        end

        best_w = reshape(global_best, d, k)
        grad_norm = norm(gradient_value(x, y, best_w, config.lambda))
        swarm_radius = mean(norm(position - global_best) for position in positions)
        step_norm = norm(global_best - previous_best)
        record!(history, iter, grad_norm, swarm_radius, global_best_score, best_w)

        if iter == 1 || iter % 25 == 0
            @printf(
                "iter=%d best_objective=%.6e grad=%.6e swarm_radius=%.6e step=%.6e\n",
                iter,
                global_best_score,
                grad_norm,
                swarm_radius,
                step_norm,
            )
        end
        if grad_norm < config.tol || (swarm_radius < config.tol && step_norm < config.tol)
            @printf("Particle swarm optimization converged at iter=%d\n", iter)
            break
        end
    end

    return reshape(global_best, d, k), history
end

run_optimizer(train_particle_swarm, "Particle Swarm Optimization")
