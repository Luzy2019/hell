include(joinpath(@__DIR__, "common.jl"))

function train_derivative_free(x::Matrix{Float64}, y::Matrix{Float64}, config::Config)
    w = zeros(Float64, size(x, 2), size(y, 2))
    history = OptimizationHistory()
    step = config.step_size > 0.0 ? config.step_size : 0.1
    best_objective = objective_value(x, y, w, config.lambda)
    coordinate_count = length(vec(w))

    for iter in 1:config.max_iter
        previous_w = copy(w)
        flat_w = vec(w)
        coordinate = mod1(iter, coordinate_count)
        accepted = false

        for direction in (1.0, -1.0)
            candidate = copy(flat_w)
            candidate[coordinate] += direction * step
            candidate_w = reshape(candidate, size(w))
            candidate_objective = objective_value(x, y, candidate_w, config.lambda)
            if candidate_objective < best_objective
                w .= candidate_w
                best_objective = candidate_objective
                accepted = true
                break
            end
        end

        if !accepted && coordinate == coordinate_count
            step *= 0.5
        end

        grad_norm = norm(gradient_value(x, y, w, config.lambda))
        step_norm = norm(w - previous_w)
        record!(history, iter, grad_norm, step_norm, best_objective, w)

        if iter == 1 || iter % 25 == 0
            @printf("iter=%d coordinate=%d search_step=%.3e grad=%.6e move=%.6e objective=%.6e\n", iter, coordinate, step, grad_norm, step_norm, best_objective)
        end
        if grad_norm < config.tol || step < config.tol
            @printf("Derivative-free coordinate search converged at iter=%d\n", iter)
            break
        end
    end

    return w, history
end

run_optimizer(train_derivative_free, "Derivative-Free Search")
