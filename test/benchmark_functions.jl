using LinearAlgebra
using Printf
using Random

const RESULT_ROOT = joinpath(@__DIR__, "results")

struct FunctionSpec
    name::String
    bounds::NTuple{4, Float64}
    start::Vector{Float64}
    target::Vector{Float64}
    target_value::Float64
    f::Function
end

struct TraceResult
    function_name::String
    algorithm_name::String
    points::Vector{Vector{Float64}}
    objectives::Vector{Float64}
    grad_norms::Vector{Float64}
    step_norms::Vector{Float64}
    converged::Bool
end

sanitize(name::String)::String = replace(lowercase(name), r"[^a-z0-9]+" => "_")

function booth(z::Vector{Float64})::Float64
    x, y = z
    return (x + 2.0 * y - 7.0)^2 + (2.0 * x + y - 5.0)^2
end

function branin(z::Vector{Float64})::Float64
    x, y = z
    a = 1.0
    b = 5.1 / (4.0 * pi^2)
    c = 5.0 / pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * pi)
    return a * (y - b * x^2 + c * x - r)^2 + s * (1.0 - t) * cos(x) + s
end

function flower(z::Vector{Float64})::Float64
    x, y = z
    radius = hypot(x, y)
    theta = atan(y, x)
    return radius + sin(4.0 * theta)
end

function rosenbrock(z::Vector{Float64})::Float64
    x, y = z
    return (1.0 - x)^2 + 100.0 * (y - x^2)^2
end

function mccormick(z::Vector{Float64})::Float64
    x, y = z
    return sin(x + y) + (x - y)^2 - 1.5 * x + 2.5 * y + 1.0
end

function benchmark_functions()::Vector{FunctionSpec}
    return [
        FunctionSpec("Booth", (-10.0, 10.0, -10.0, 10.0), [-8.0, 9.0], [1.0, 3.0], 0.0, booth),
        FunctionSpec("Branin", (-5.0, 10.0, 0.0, 15.0), [-4.0, 14.0], [-pi, 12.275], 0.397887, branin),
        FunctionSpec("Flower", (-3.0, 3.0, -3.0, 3.0), [2.5, 2.5], [0.0, 0.0], -1.0, flower),
        FunctionSpec("Rosenbrock", (-2.0, 2.0, -1.0, 3.0), [-1.2, 1.0], [1.0, 1.0], 0.0, rosenbrock),
        FunctionSpec("McCormick", (-1.5, 4.0, -3.0, 4.0), [3.5, 3.0], [-0.54719, -1.54719], -1.9133, mccormick),
    ]
end

function clamp_to_bounds(z::Vector{Float64}, bounds::NTuple{4, Float64})::Vector{Float64}
    x_min, x_max, y_min, y_max = bounds
    return [clamp(z[1], x_min, x_max), clamp(z[2], y_min, y_max)]
end

function numerical_gradient(f::Function, z::Vector{Float64})::Vector{Float64}
    grad = zeros(Float64, length(z))
    for i in eachindex(z)
        h = 1e-6 * max(1.0, abs(z[i]))
        forward = copy(z)
        backward = copy(z)
        forward[i] += h
        backward[i] -= h
        grad[i] = (f(forward) - f(backward)) / (2.0 * h)
    end
    return grad
end

function numerical_hessian(f::Function, z::Vector{Float64})::Matrix{Float64}
    n = length(z)
    hessian = zeros(Float64, n, n)
    for i in 1:n
        h = 1e-4 * max(1.0, abs(z[i]))
        forward = copy(z)
        backward = copy(z)
        forward[i] += h
        backward[i] -= h
        hessian[:, i] .= (numerical_gradient(f, forward) - numerical_gradient(f, backward)) ./ (2.0 * h)
    end
    return Symmetric(0.5 .* (hessian .+ hessian'))
end

function armijo_step(spec::FunctionSpec, z::Vector{Float64}, direction::Vector{Float64}, grad::Vector{Float64}; initial_alpha::Float64 = 1.0)::Float64
    alpha = initial_alpha
    current = spec.f(z)
    descent = dot(grad, direction)
    if descent >= 0.0
        return 0.0
    end

    while alpha > 1e-12
        candidate = clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        if spec.f(candidate) <= current + 1e-4 * alpha * descent
            break
        end
        alpha *= 0.5
    end
    return alpha
end

function add_state!(
    points::Vector{Vector{Float64}},
    objectives::Vector{Float64},
    grad_norms::Vector{Float64},
    step_norms::Vector{Float64},
    spec::FunctionSpec,
    z::Vector{Float64},
    step_norm::Float64,
)::Nothing
    push!(points, copy(z))
    push!(objectives, spec.f(z))
    push!(grad_norms, norm(numerical_gradient(spec.f, z)))
    push!(step_norms, step_norm)
    return nothing
end

function finish_trace(spec::FunctionSpec, algorithm::String, points, objectives, grad_norms, step_norms, tol::Float64)::TraceResult
    converged = grad_norms[end] < tol || abs(objectives[end] - spec.target_value) < tol
    return TraceResult(spec.name, algorithm, points, objectives, grad_norms, step_norms, converged)
end

function gradient_descent(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)
    previous_z = copy(z)
    previous_grad = numerical_gradient(spec.f, z)
    alpha = 1e-2

    for iter in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        if iter > 1
            s = z - previous_z
            q = grad - previous_grad
            sq = dot(s, q)
            if sq > 0.0
                alpha = min(max(dot(s, s) / sq, 1e-8), 1.0)
            end
        end
        previous_z .= z
        previous_grad .= grad
        direction = -grad
        step_alpha = armijo_step(spec, z, direction, grad; initial_alpha = alpha)
        next_z = clamp_to_bounds(z .+ step_alpha .* direction, spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Gradient Descent", points, objectives, grad_norms, step_norms, tol)
end

function adam(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)
    m = zeros(Float64, 2)
    v = zeros(Float64, 2)
    alpha = 0.03

    for iter in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        m .= 0.9 .* m .+ 0.1 .* grad
        v .= 0.999 .* v .+ 0.001 .* (grad .^ 2)
        m_hat = m ./ (1.0 - 0.9^iter)
        v_hat = v ./ (1.0 - 0.999^iter)
        next_z = clamp_to_bounds(z .- alpha .* m_hat ./ (sqrt.(v_hat) .+ 1e-8), spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "SGD Adam", points, objectives, grad_norms, step_norms, tol)
end

function subgradient_descent(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)
    base_alpha = 0.05

    for iter in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        alpha = base_alpha / sqrt(iter)
        next_z = clamp_to_bounds(z .- alpha .* grad, spec.bounds)
        if spec.f(next_z) > spec.f(z)
            alpha *= 0.2
            next_z = clamp_to_bounds(z .- alpha .* grad, spec.bounds)
        end
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Subgradient Descent", points, objectives, grad_norms, step_norms, tol)
end

function newton_method(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        hessian = numerical_hessian(spec.f, z)
        direction = -(hessian + 1e-8 * I(2)) \ grad
        if dot(grad, direction) >= 0.0
            direction = -grad
        end
        next_z = clamp_to_bounds(z .+ direction, spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Newton", points, objectives, grad_norms, step_norms, tol)
end

function damped_newton(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        hessian = numerical_hessian(spec.f, z)
        direction = -(hessian + 1e-8 * I(2)) \ grad
        if dot(grad, direction) >= 0.0
            direction = -grad
        end
        alpha = armijo_step(spec, z, direction, grad)
        next_z = clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Damped Newton", points, objectives, grad_norms, step_norms, tol)
end

function cubic_newton(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        hessian = numerical_hessian(spec.f, z)
        sigma = max(1e-4, norm(grad))
        direction = -(hessian + sigma * I(2)) \ grad
        if dot(grad, direction) >= 0.0
            direction = -grad
        end
        alpha = armijo_step(spec, z, direction, grad)
        next_z = clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Cubic Newton", points, objectives, grad_norms, step_norms, tol)
end

function bfgs(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    inv_hessian = Matrix{Float64}(I, 2, 2)
    grad = numerical_gradient(spec.f, z)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        if norm(grad) < tol
            break
        end
        previous_z = copy(z)
        previous_grad = copy(grad)
        direction = -inv_hessian * grad
        if dot(grad, direction) >= 0.0
            direction = -grad
            inv_hessian .= I(2)
        end
        alpha = armijo_step(spec, z, direction, grad)
        z .= clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        grad = numerical_gradient(spec.f, z)
        s = z - previous_z
        q = grad - previous_grad
        sq = dot(s, q)
        if sq > 1e-12
            rho = 1.0 / sq
            v = Matrix{Float64}(I, 2, 2) - rho .* (s * q')
            inv_hessian = v * inv_hessian * v' + rho .* (s * s')
        end
        step_norm = norm(s)
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "BFGS Quasi-Newton", points, objectives, grad_norms, step_norms, tol)
end

function nonlinear_cg(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    grad = numerical_gradient(spec.f, z)
    direction = -grad
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        if norm(grad) < tol
            break
        end
        previous_z = copy(z)
        previous_grad = copy(grad)
        if dot(grad, direction) >= 0.0
            direction = -grad
        end
        alpha = armijo_step(spec, z, direction, grad)
        z .= clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        grad = numerical_gradient(spec.f, z)
        beta = max(0.0, dot(grad, grad - previous_grad) / max(dot(previous_grad, previous_grad), eps(Float64)))
        direction .= -grad .+ beta .* direction
        step_norm = norm(z - previous_z)
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Nonlinear Conjugate Gradient", points, objectives, grad_norms, step_norms, tol)
end

function line_search_coordinate(spec::FunctionSpec, z::Vector{Float64}, direction::Vector{Float64})::Vector{Float64}
    best = copy(z)
    best_value = spec.f(z)
    for alpha in range(-2.0, 2.0; length = 81)
        candidate = clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        value = spec.f(candidate)
        if value < best_value
            best .= candidate
            best_value = value
        end
    end
    return best
end

function conjugate_direction(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    directions = [[1.0, 0.0], [0.0, 1.0]]
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        previous_cycle = copy(z)
        for direction in directions
            next_z = line_search_coordinate(spec, z, direction)
            step_norm = norm(next_z - z)
            z .= next_z
            add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        end
        new_direction = z - previous_cycle
        if norm(new_direction) > tol
            next_z = line_search_coordinate(spec, z, new_direction / norm(new_direction))
            step_norm = norm(next_z - z)
            z .= next_z
            add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
            directions = [directions[2], new_direction / norm(new_direction)]
        end
        if norm(numerical_gradient(spec.f, z)) < tol || norm(z - previous_cycle) < tol
            break
        end
    end
    return finish_trace(spec, "Conjugate Direction", points, objectives, grad_norms, step_norms, tol)
end

function cg_solve(a::Matrix{Float64}, b::Vector{Float64}; max_inner::Int = 8)::Vector{Float64}
    x = zeros(Float64, length(b))
    r = b - a * x
    p = copy(r)
    rs_old = dot(r, r)
    for _ in 1:max_inner
        ap = a * p
        denom = dot(p, ap)
        if !isfinite(denom) || abs(denom) <= eps(Float64)
            break
        end
        alpha = rs_old / denom
        if !isfinite(alpha)
            break
        end
        x .+= alpha .* p
        r .-= alpha .* ap
        rs_new = dot(r, r)
        if !isfinite(rs_new)
            break
        end
        if sqrt(rs_new) < 1e-10
            break
        end
        p .= r .+ (rs_new / max(rs_old, eps(Float64))) .* p
        rs_old = rs_new
    end
    return x
end

function krylov_newton_cg(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        grad = numerical_gradient(spec.f, z)
        if norm(grad) < tol
            break
        end
        hessian = Matrix(numerical_hessian(spec.f, z)) + max(1e-6, 1e-4 * norm(grad)) * I(2)
        direction = cg_solve(hessian, -grad)
        if any(!isfinite, direction) || norm(direction) == 0.0 || dot(grad, direction) >= 0.0
            direction = -grad
        end
        alpha = armijo_step(spec, z, direction, grad)
        next_z = clamp_to_bounds(z .+ alpha .* direction, spec.bounds)
        step_norm = norm(next_z - z)
        z .= next_z
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if step_norm < tol
            break
        end
    end
    return finish_trace(spec, "Krylov Newton-CG", points, objectives, grad_norms, step_norms, tol)
end

function pattern_search(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    z = copy(spec.start)
    step = 0.5 * max(spec.bounds[2] - spec.bounds[1], spec.bounds[4] - spec.bounds[3]) / 10.0
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        previous_z = copy(z)
        best = copy(z)
        best_value = spec.f(z)
        for direction in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0])
            candidate = clamp_to_bounds(z .+ step .* direction, spec.bounds)
            value = spec.f(candidate)
            if value < best_value
                best .= candidate
                best_value = value
            end
        end
        if best_value < spec.f(z)
            z .= best
            pattern = z - previous_z
            candidate = clamp_to_bounds(z .+ pattern, spec.bounds)
            if spec.f(candidate) < spec.f(z)
                z .= candidate
            end
        else
            step *= 0.5
        end
        step_norm = norm(z - previous_z)
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if norm(numerical_gradient(spec.f, z)) < tol || (step < tol * 1e-4 && step_norm < tol)
            break
        end
    end
    return finish_trace(spec, "Derivative-Free Pattern Search", points, objectives, grad_norms, step_norms, tol)
end

function genetic_algorithm(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    population_size = 50
    mutation_scale = 0.2 * max(spec.bounds[2] - spec.bounds[1], spec.bounds[4] - spec.bounds[3])
    population = [
        [
            rand() * (spec.bounds[2] - spec.bounds[1]) + spec.bounds[1],
            rand() * (spec.bounds[4] - spec.bounds[3]) + spec.bounds[3],
        ]
        for _ in 1:population_size
    ]
    scores = [spec.f(member) for member in population]
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    best = copy(population[argmin(scores)])
    add_state!(points, objectives, grad_norms, step_norms, spec, best, 0.0)

    for _ in 1:max_iter
        previous_best = copy(best)
        order = sortperm(scores)
        new_population = [copy(population[order[1]]), copy(population[order[2]])]
        while length(new_population) < population_size
            candidates_a = rand(1:population_size, 3)
            candidates_b = rand(1:population_size, 3)
            parent_a = population[candidates_a[argmin(scores[candidates_a])]]
            parent_b = population[candidates_b[argmin(scores[candidates_b])]]
            mix = rand()
            child = mix .* parent_a .+ (1.0 - mix) .* parent_b
            child .+= mutation_scale .* randn(2)
            child .= clamp_to_bounds(child, spec.bounds)
            push!(new_population, child)
        end
        population = new_population
        scores = [spec.f(member) for member in population]
        mutation_scale *= 0.995
        best .= population[argmin(scores)]
        step_norm = norm(best - previous_best)
        add_state!(points, objectives, grad_norms, step_norms, spec, best, step_norm)
        if norm(numerical_gradient(spec.f, best)) < tol || abs(spec.f(best) - spec.target_value) < tol
            break
        end
    end
    return finish_trace(spec, "Genetic Algorithm", points, objectives, grad_norms, step_norms, tol)
end

function particle_swarm(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    population_size = 50
    positions = [
        [
            rand() * (spec.bounds[2] - spec.bounds[1]) + spec.bounds[1],
            rand() * (spec.bounds[4] - spec.bounds[3]) + spec.bounds[3],
        ]
        for _ in 1:population_size
    ]
    velocities = [zeros(Float64, 2) for _ in 1:population_size]
    personal_best = deepcopy(positions)
    personal_scores = [spec.f(position) for position in positions]
    best_index = argmin(personal_scores)
    global_best = copy(personal_best[best_index])
    global_score = personal_scores[best_index]
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, global_best, 0.0)

    for _ in 1:max_iter
        previous_best = copy(global_best)
        for i in 1:population_size
            r1 = rand(2)
            r2 = rand(2)
            velocities[i] .= 0.72 .* velocities[i] .+
                             1.49 .* r1 .* (personal_best[i] .- positions[i]) .+
                             1.49 .* r2 .* (global_best .- positions[i])
            positions[i] .= clamp_to_bounds(positions[i] .+ velocities[i], spec.bounds)
            score = spec.f(positions[i])
            if score < personal_scores[i]
                personal_best[i] .= positions[i]
                personal_scores[i] = score
                if score < global_score
                    global_best .= positions[i]
                    global_score = score
                end
            end
        end
        step_norm = norm(global_best - previous_best)
        add_state!(points, objectives, grad_norms, step_norms, spec, global_best, step_norm)
        if norm(numerical_gradient(spec.f, global_best)) < tol || abs(spec.f(global_best) - spec.target_value) < tol
            break
        end
    end
    return finish_trace(spec, "Particle Swarm Optimization", points, objectives, grad_norms, step_norms, tol)
end

function admm_proximal_split(spec::FunctionSpec; max_iter::Int, tol::Float64)::TraceResult
    x = copy(spec.start)
    z = copy(spec.start)
    u = zeros(Float64, 2)
    rho = 1.0
    points = Vector{Vector{Float64}}()
    objectives = Float64[]
    grad_norms = Float64[]
    step_norms = Float64[]
    add_state!(points, objectives, grad_norms, step_norms, spec, z, 0.0)

    for _ in 1:max_iter
        previous_z = copy(z)
        for _inner in 1:20
            grad = numerical_gradient(spec.f, x) .+ rho .* (x .- z .+ u)
            x .= clamp_to_bounds(x .- 0.05 .* grad ./ max(1.0, norm(grad)), spec.bounds)
        end
        z .= clamp_to_bounds(x .+ u, spec.bounds)
        u .+= x .- z
        step_norm = norm(z - previous_z)
        add_state!(points, objectives, grad_norms, step_norms, spec, z, step_norm)
        if norm(numerical_gradient(spec.f, z)) < tol || step_norm < tol
            break
        end
    end
    return finish_trace(spec, "ADMM Proximal Split", points, objectives, grad_norms, step_norms, tol)
end

function algorithms()
    return [
        gradient_descent,
        adam,
        subgradient_descent,
        newton_method,
        damped_newton,
        cubic_newton,
        bfgs,
        nonlinear_cg,
        conjugate_direction,
        krylov_newton_cg,
        pattern_search,
        genetic_algorithm,
        particle_swarm,
        admm_proximal_split,
    ]
end

function write_trace_csv(result::TraceResult)::Nothing
    trace_dir = joinpath(RESULT_ROOT, "iterations", sanitize(result.function_name))
    mkpath(trace_dir)
    path = joinpath(trace_dir, "$(sanitize(result.algorithm_name)).csv")
    open(path, "w") do file
        println(file, "iter,x,y,objective,grad_norm,step_norm")
        for i in eachindex(result.points)
            @printf(
                file,
                "%d,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                i - 1,
                result.points[i][1],
                result.points[i][2],
                result.objectives[i],
                result.grad_norms[i],
                result.step_norms[i],
            )
        end
    end
    return nothing
end

function write_function_data(specs::Vector{FunctionSpec})::Nothing
    data_dir = joinpath(RESULT_ROOT, "data")
    mkpath(data_dir)
    open(joinpath(data_dir, "test_functions.csv"), "w") do file
        println(file, "name,x_min,x_max,y_min,y_max,start_x,start_y,target_x,target_y,target_value")
        for spec in specs
            @printf(
                file,
                "%s,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                spec.name,
                spec.bounds[1],
                spec.bounds[2],
                spec.bounds[3],
                spec.bounds[4],
                spec.start[1],
                spec.start[2],
                spec.target[1],
                spec.target[2],
                spec.target_value,
            )
        end
    end
    return nothing
end

function write_summary(results::Vector{TraceResult})::Nothing
    mkpath(RESULT_ROOT)
    open(joinpath(RESULT_ROOT, "summary.csv"), "w") do file
        println(file, "function,algorithm,final_x,final_y,objective,grad_norm,iterations,converged")
        for result in results
            point = result.points[end]
            @printf(
                file,
                "%s,%s,%.12e,%.12e,%.12e,%.12e,%d,%s\n",
                result.function_name,
                result.algorithm_name,
                point[1],
                point[2],
                result.objectives[end],
                result.grad_norms[end],
                length(result.points) - 1,
                string(result.converged),
            )
        end
    end
    return nothing
end

scaled(value, low, high, screen_low, screen_high) = screen_low + (value - low) / (high - low) * (screen_high - screen_low)

function contour_crossing(x1, y1, v1, x2, y2, v2, level)
    if isapprox(v1, v2) || level < min(v1, v2) || level > max(v1, v2)
        return nothing
    end
    t = (level - v1) / (v2 - v1)
    return [x1 + t * (x2 - x1), y1 + t * (y2 - y1)]
end

function sampled_points(points::Vector{Vector{Float64}}, max_points::Int = 500)::Vector{Vector{Float64}}
    stride = max(1, ceil(Int, length(points) / max_points))
    sampled = copy(points[1:stride:end])
    if sampled[end] != points[end]
        push!(sampled, points[end])
    end
    return sampled
end

function point_string(points::Vector{Vector{Float64}}, spec::FunctionSpec, width::Float64, height::Float64, margin::Float64)::String
    x_min, x_max, y_min, y_max = spec.bounds
    return join([
        string(
            round(scaled(point[1], x_min, x_max, margin, width - margin); digits = 2),
            ",",
            round(height - scaled(point[2], y_min, y_max, margin, height - margin); digits = 2),
        )
        for point in sampled_points(points)
    ], " ")
end

function write_plot(spec::FunctionSpec, results::Vector{TraceResult}, output_path::String; combined::Bool)::Nothing
    width = 920.0
    height = 720.0
    margin = 76.0
    x_min, x_max, y_min, y_max = spec.bounds
    grid_size = 90
    x_values = collect(range(x_min, x_max; length = grid_size))
    y_values = collect(range(y_min, y_max; length = grid_size))
    raw_values = [spec.f([x, y]) for x in x_values, y in y_values]
    min_value = minimum(raw_values)
    log_values = log10.(raw_values .- min_value .+ 1e-8)
    max_level = min(5.0, maximum(log_values))
    levels = collect(range(-7.0, max_level; length = 18))
    colors = ["#dc2626", "#2563eb", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be123c", "#4d7c0f", "#7c3aed", "#0f766e", "#b45309", "#64748b", "#db2777", "#1d4ed8"]

    sx(x) = scaled(x, x_min, x_max, margin, width - margin)
    sy(y) = height - scaled(y, y_min, y_max, margin, height - margin)

    mkpath(dirname(output_path))
    open(output_path, "w") do file
        title = combined ? "$(spec.name) Function - All Algorithms" : "$(spec.name) Function - $(results[1].algorithm_name)"
        println(file, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height">""")
        println(file, """<rect width="100%" height="100%" fill="white"/>""")
        println(file, """<text x="$(width / 2)" y="34" text-anchor="middle" font-size="22" font-family="Arial">$title</text>""")
        println(file, """<line x1="$margin" y1="$(height - margin)" x2="$(width - margin)" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<line x1="$margin" y1="$margin" x2="$margin" y2="$(height - margin)" stroke="#333"/>""")
        println(file, """<text x="$(width / 2)" y="$(height - 22)" text-anchor="middle" font-size="14" font-family="Arial">x1</text>""")
        println(file, """<text x="24" y="$(height / 2)" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 24 $(height / 2))">x2</text>""")

        for level in levels
            for i in 1:(grid_size - 1)
                for j in 1:(grid_size - 1)
                    x1, x2 = x_values[i], x_values[i + 1]
                    y1, y2 = y_values[j], y_values[j + 1]
                    v11 = log_values[i, j]
                    v21 = log_values[i + 1, j]
                    v22 = log_values[i + 1, j + 1]
                    v12 = log_values[i, j + 1]
                    crossings = Vector{Vector{Float64}}()
                    for crossing in (
                        contour_crossing(x1, y1, v11, x2, y1, v21, level),
                        contour_crossing(x2, y1, v21, x2, y2, v22, level),
                        contour_crossing(x2, y2, v22, x1, y2, v12, level),
                        contour_crossing(x1, y2, v12, x1, y1, v11, level),
                    )
                        if crossing !== nothing
                            push!(crossings, crossing)
                        end
                    end
                    if length(crossings) >= 2
                        p1, p2 = crossings[1], crossings[2]
                        println(file, """<line x1="$(round(sx(p1[1]); digits = 2))" y1="$(round(sy(p1[2]); digits = 2))" x2="$(round(sx(p2[1]); digits = 2))" y2="$(round(sy(p2[2]); digits = 2))" stroke="#cbd5e1" stroke-width="1"/>""")
                    end
                end
            end
        end

        for (index, result) in enumerate(results)
            color = colors[mod1(index, length(colors))]
            println(file, """<polyline points="$(point_string(result.points, spec, width, height, margin))" fill="none" stroke="$color" stroke-width="$(combined ? 1.8 : 2.8)" opacity="0.92"/>""")
            start_point = result.points[1]
            end_point = result.points[end]
            println(file, """<circle cx="$(sx(start_point[1]))" cy="$(sy(start_point[2]))" r="4" fill="#16a34a"/>""")
            println(file, """<circle cx="$(sx(end_point[1]))" cy="$(sy(end_point[2]))" r="4" fill="$color"/>""")
            if combined
                legend_y = margin + 20 + 18 * (index - 1)
                println(file, """<line x1="$(width - 290)" y1="$legend_y" x2="$(width - 260)" y2="$legend_y" stroke="$color" stroke-width="3"/>""")
                println(file, """<text x="$(width - 252)" y="$(legend_y + 5)" font-size="12" font-family="Arial">$(result.algorithm_name)</text>""")
            end
        end

        println(file, """<circle cx="$(sx(spec.target[1]))" cy="$(sy(spec.target[2]))" r="5" fill="#2563eb"/>""")
        println(file, """<text x="$(margin + 8)" y="$(margin + 20)" font-size="13" font-family="Arial">green=start, colored=end/path, blue=known optimum or reference point</text>""")
        println(file, "</svg>")
    end
    return nothing
end

function write_plots(specs::Vector{FunctionSpec}, results::Vector{TraceResult})::Nothing
    for spec in specs
        function_results = [result for result in results if result.function_name == spec.name]
        write_plot(spec, function_results, joinpath(RESULT_ROOT, "plots", sanitize(spec.name), "all_algorithms.svg"); combined = true)
        for result in function_results
            write_plot(spec, [result], joinpath(RESULT_ROOT, "plots", sanitize(spec.name), "$(sanitize(result.algorithm_name)).svg"); combined = false)
        end
    end
    return nothing
end

function parse_flag(args::Vector{String}, name::String, default::String)::String
    index = findfirst(==(name), args)
    if index === nothing
        return default
    end
    if index == length(args)
        error("missing value for $name")
    end
    return args[index + 1]
end

function main(args::Vector{String})::Nothing
    Random.seed!(parse(Int, parse_flag(args, "--seed", "42")))
    max_iter = parse(Int, parse_flag(args, "--max-iter", "1500"))
    tol = parse(Float64, parse_flag(args, "--tol", "1e-5"))
    specs = benchmark_functions()
    results = TraceResult[]

    write_function_data(specs)
    for spec in specs
        @printf("testing %s\n", spec.name)
        for algorithm in algorithms()
            result = algorithm(spec; max_iter = max_iter, tol = tol)
            push!(results, result)
            write_trace_csv(result)
            @printf(
                "  %-34s f=%.6e grad=%.3e iter=%d converged=%s\n",
                result.algorithm_name,
                result.objectives[end],
                result.grad_norms[end],
                length(result.points) - 1,
                string(result.converged),
            )
        end
    end

    write_summary(results)
    write_plots(specs, results)
    @printf("wrote benchmark outputs to %s\n", RESULT_ROOT)
    return nothing
end

main(ARGS)
