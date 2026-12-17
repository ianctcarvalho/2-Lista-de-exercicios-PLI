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

# reading problem sizes: N (nós origem/destino), H (hubs candidatos)
s = split(readline(data))
num_N = parse(Int, s[1])
num_H = parse(Int, s[2])

# memory allocation
a = zeros(num_H)                         # custo fixo de abrir hub k
w = zeros(num_N, num_N)                  # fluxo/demanda entre i e j
c = zeros(num_N, num_N, num_H, num_H)    # custo c_{ijkm}

# reading fixed costs a[k]
row_a = split(readline(data))
for k = 1:num_H
    a[k] = parse(Float64, row_a[k])
end

# reading demand matrix w[i,j]
for i = 1:num_N
    row = split(readline(data))
    for j = 1:num_N
        w[i, j] = parse(Float64, row[j])
    end
end

# reading routing cost c[i,j,k,m] (para cada par i,j, lê matriz H x H)
for i = 1:num_N, j = 1:num_N
    for k = 1:num_H
        row = split(readline(data))
        for m = 1:num_H
            c[i, j, k, m] = parse(Float64, row[m])
        end
    end
end

########## Subproblema Lagrangeano (SP) ##########

SP = Model(HiGHS.Optimizer)
set_silent(SP)

@variable(SP, y[k=1:num_H], Bin)
@variable(SP, x[i=1:num_N, j=1:num_N, k=1:num_H, m=1:num_H] >= 0)

# Restrições (2): acoplamento fluxo-hub
@constraint(SP, hub_cap[i=1:num_N, j=1:num_N, k=1:num_H],
    sum(x[i, j, m, k] for m in 1:num_H if m != k) +
    sum(x[i, j, k, m] for m in 1:num_H) <= w[i, j] * y[k]
)

function solve_lagrangian_subproblem(model, u)
    @objective(model, Min,
        sum(a[k] * model[:y][k] for k in 1:num_H) +
        sum((c[i, j, k, m] - u[i, j]) * model[:x][i, j, k, m]
            for i in 1:num_N, j in 1:num_N, k in 1:num_H, m in 1:num_H) +
        sum(u[i, j] * w[i, j] for i in 1:num_N, j in 1:num_N)
    )
    optimize!(model)
    return objective_value(model), value.(model[:x]), value.(model[:y])
end

########## Método dos Subgradientes ##########

u = zeros(num_N, num_N)     # multiplicadores livres em sinal (igualdade)
best_LB = -Inf
UB = 500.0                  # chute inicial de limitante superior (ajuste conforme instância)
zeta = 2.0
no_improv = 0
start = time()

println("\n   Relaxação Lagrangeana : Localização de Hubs")
println("=========================================================")
println("Iteration    Current LB      Best LB      ||g||   Time[s]")

for iter = 1:200
    lr_val, xk, yk = solve_lagrangian_subproblem(SP, u)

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

    # Subgradiente g[i,j] = w[i,j] - sum_{k,m} x[i,j,k,m]
    g = [w[i, j] - sum(xk[i, j, k, m] for k in 1:num_H, m in 1:num_H)
         for i in 1:num_N, j in 1:num_N]
    norm_g = norm(g)

    elapsed = time() - start
    print_iteration(iter, lr_val, best_LB, norm_g, elapsed)

    if norm_g < 1e-5 || zeta < 1e-4
        break
    end

    step = zeta * (UB - lr_val) / (norm_g^2)
    # Sem projeção: u[i,j] é livre pois a restrição (3) é de igualdade
    global u = u .+ step .* g
end

println("\nLimitante Dual Lagrangeano (Best LB): ", best_LB)