using JuMP
using Printf
using HiGHS
using LinearAlgebra

function print_iteration(k, args...)
    f(x) = Printf.@sprintf("%12.4f", x)
    println(lpad(k, 9), " ", join(f.(args), " "))
    return
end

# open data file
data = open(ARGS[1], "r")

# I (produtos), T (períodos), K (recursos), M (Big-M)
s = split(readline(data))
num_I = parse(Int, s[1])
num_T = parse(Int, s[2])
num_K = parse(Int, s[3])
M_big = parse(Float64, s[4])

# memory allocation
p     = zeros(num_I, num_T)
f     = zeros(num_I, num_T)
h     = zeros(num_I, num_T)
d     = zeros(num_I, num_T)
alpha = zeros(num_I, num_K)
beta  = zeros(num_I, num_K)
L     = zeros(num_T, num_K)

for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T p[i,t] = parse(Float64, row[t]) end
end
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T f[i,t] = parse(Float64, row[t]) end
end
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T h[i,t] = parse(Float64, row[t]) end
end
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T d[i,t] = parse(Float64, row[t]) end
end
for i = 1:num_I
    row = split(readline(data))
    for k = 1:num_K alpha[i,k] = parse(Float64, row[k]) end
end
for i = 1:num_I
    row = split(readline(data))
    for k = 1:num_K beta[i,k] = parse(Float64, row[k]) end
end
for t = 1:num_T
    row = split(readline(data))
    for k = 1:num_K L[t,k] = parse(Float64, row[k]) end
end

########## Subproblemas Lagrangeanos SP[i] ##########

SP = [Model(HiGHS.Optimizer) for i = 1:num_I]
for i = 1:num_I
    set_silent(SP[i])
    @variable(SP[i], x[t=1:num_T] >= 0)
    @variable(SP[i], s[t=0:num_T] >= 0)
    @variable(SP[i], y[t=1:num_T], Bin)
    fix(s[0], 0.0; force = true)
    @constraint(SP[i], bal[t=1:num_T], s[t-1] + x[t] == d[i,t] + s[t])
    @constraint(SP[i], setup[t=1:num_T], x[t] <= M_big * y[t])
end

function solve_lagrangian_subproblems(SP, u)
    total_obj = -sum(u[t,k] * L[t,k] for t = 1:num_T, k = 1:num_K)
    xk = zeros(num_I, num_T)
    yk = zeros(num_I, num_T)

    for i = 1:num_I
        @objective(SP[i], Min,
            sum((p[i,t] + sum(alpha[i,k] * u[t,k] for k = 1:num_K)) * SP[i][:x][t] +
                (f[i,t] + sum(beta[i,k]  * u[t,k] for k = 1:num_K)) * SP[i][:y][t] +
                h[i,t] * SP[i][:s][t] for t = 1:num_T)
        )
        optimize!(SP[i])
        total_obj += objective_value(SP[i])
        for t = 1:num_T
            xk[i,t] = value(SP[i][:x][t])
            yk[i,t] = value(SP[i][:y][t])
        end
    end
    return total_obj, xk, yk
end

########## Método dos Subgradientes ##########

u = zeros(num_T, num_K)
best_LB = -Inf
UB = 300.0
zeta = 2.0
no_improv = 0
start = time()

println("\n   Relaxação Lagrangeana : Método dos Subgradientes")
println("=========================================================")
println("Iteration    Current LB      Best LB      ||g||   Time[s]")

for iter = 1:200
    lr_val, xk, yk = solve_lagrangian_subproblems(SP, u)

    if lr_val > best_LB + 1e-6
        global best_LB = lr_val
        global no_improv = 0
    else
        global no_improv += 1
    end

    if no_improv >= 15
        global zeta *= 0.5
        global no_improv = 0
    end

    # Subgradiente g[t,k] = sum_i (alpha[i,k]*x[i,t] + beta[i,k]*y[i,t]) - L[t,k]
    g = [sum(alpha[i,k]*xk[i,t] + beta[i,k]*yk[i,t] for i = 1:num_I) - L[t,k] for t = 1:num_T, k = 1:num_K]
    norm_g = norm(g)

    elapsed = time() - start
    print_iteration(iter, lr_val, best_LB, norm_g, elapsed)

    if norm_g < 1e-5 || zeta < 1e-4
        break
    end

    step = zeta * (UB - lr_val) / (norm_g^2)
    # Projeção em u >= 0 (restrições <=)
    global u = max.(0.0, u .+ step .* g)
end

println("\nLimitante Dual Lagrangeano (Best LB): ", best_LB)