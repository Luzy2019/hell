include(joinpath(@__DIR__, "common.jl"))

# 遗传算法

function chromosome_objective(
    x::Matrix{Float64},
    y::Matrix{Float64},
    chromosome::Vector{Float64},
    d::Int,
    k::Int,
    lambda::Float64,
)::Float64
    return objective_value(x, y, reshape(chromosome, d, k), lambda)
end

function tournament_select(scores::Vector{Float64}, tournament_size::Int)::Int
    candidates = rand(1:length(scores), tournament_size)
    return candidates[argmin(scores[candidates])]
end

function train_genetic_algorithm(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    d = size(x, 2)
    k = size(y, 2)
    dimension = d * k
    population_size = min(max(config.batch_size, 12), 50)
    if isodd(population_size)
        population_size += 1
    end

    init_scale = config.step_size > 0.0 ? config.step_size : 0.1
    mutation_scale = init_scale
    mutation_rate = min(0.2, max(1.0 / dimension, 0.02))
    elite_count = 2
    tournament_size = 3

    population = [init_scale .* randn(dimension) for _ in 1:population_size]
    scores = [
        chromosome_objective(x, y, chromosome, d, k, config.lambda)
        for chromosome in population
    ]
    history = OptimizationHistory()

    for iter in 1:config.max_iter
        order = sortperm(scores)
        previous_best = copy(population[order[1]])
        new_population = [copy(population[order[i]]) for i in 1:elite_count]

        while length(new_population) < population_size
            parent_a = population[tournament_select(scores, tournament_size)]
            parent_b = population[tournament_select(scores, tournament_size)]
            mix = rand()
            child_a = mix .* parent_a .+ (1 - mix) .* parent_b
            child_b = mix .* parent_b .+ (1 - mix) .* parent_a

            for child in (child_a, child_b)
                mutation_mask = rand(dimension) .< mutation_rate
                child .+= mutation_mask .* (mutation_scale .* randn(dimension))
                push!(new_population, child)
                if length(new_population) == population_size
                    break
                end
            end
        end

        population = new_population
        scores = [
            chromosome_objective(x, y, chromosome, d, k, config.lambda)
            for chromosome in population
        ]
        best_index = argmin(scores)
        best = population[best_index]
        best_score = scores[best_index]
        best_w = reshape(best, d, k)

        grad_norm = norm(gradient_value(x, y, best_w, config.lambda))
        diversity = mean(norm(chromosome - best) for chromosome in population)
        step_norm = norm(best - previous_best)
        record!(history, iter, grad_norm, diversity, best_score, best_w)

        mutation_scale *= 0.995

        if iter == 1 || iter % 25 == 0
            @printf(
                "iter=%d best_objective=%.6e grad=%.6e diversity=%.6e step=%.6e\n",
                iter,
                best_score,
                grad_norm,
                diversity,
                step_norm,
            )
        end
        if grad_norm < config.tol || (diversity < config.tol && step_norm < config.tol)
            @printf("Genetic algorithm converged at iter=%d\n", iter)
            break
        end
    end

    best_index = argmin(scores)
    return reshape(population[best_index], d, k), history
end

run_optimizer(train_genetic_algorithm, "Genetic Algorithm")
