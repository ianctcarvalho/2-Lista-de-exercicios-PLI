###################################################
# Relaxação Lagrangeana + Método dos Subgradientes
# Projeto de Rede Multiproduto Não-Capacitado
# (Parte III - Questão 1c)
###################################################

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

# reading problem sizes: num_V (nós), num_A (arcos), num_K (commodities)
s = split(readline(data))
num_V = parse(Int, s[1])
num_A = parse(Int, s[2])
num_K = parse(Int, s[3])

# memory allocation for arcs
orig_arc = zeros(Int, num_A)
dest_arc = zeros(Int, num_A)
f_arc    = zeros(num_A)                 # custo fixo f_{ij}

for e = 1:num_A
    row = split(readline(data))
    orig_arc[e] = parse(Int, row[1])
    dest_arc[e] = parse(Int, row[2])
    f_arc[e]    = parse(Float64, row[3])
end

# memory allocation for commodities
O_k = zeros(Int, num_K)
D_k = zeros(Int, num_K)
d_k = zeros(num_K)
c_k = zeros(num_K, num_A)               # custo c_{ij}^k

for k = 1:num_K
    row = split(readline(data))
    O_k[k] = parse(Int, row[1])
    D_k[k] = parse(Int, row[2])
    d_k[k] = parse(Float64, row[3])
    row_c = split(readline(data))
    for e = 1:num_A
        c_k[k, e] = parse(Float64, row_c[e])
    end
end

########## Subproblemas Lagrangeanos SP[k] (Caminho Mínimo) ##########

SP = [Model(HiGHS.Optimizer) for k = 1:num_K]
for k = 1:num_K
    set_silent(SP[k])
    @variable(SP[k], x[e=1:num_A] >= 0)
    # Restrições (22): conservação de fluxo
    for i = 1:num_V
        rhs = (i == O_k[k]) ? d_k[k] : ((i == D_k[k]) ? -d_k[k] : 0.0)
        @constraint(SP[k],
            sum(x[e] for e in 1:num_A if orig_arc[e] == i) -
            sum(x[e] for e in 1:num_A if dest_arc[e] == i) == rhs
        )
    end
end

function solve_lagrangian_subproblems(SP, u)
    total_obj = 0.0
    xk = zeros(num_K, num_A)
    yk = zeros(num_A)

    # 1. Resolve |K| subproblemas independentes de fluxo (x)
    for k = 1:num_K
        @objective(SP[k], Min,
            sum((c_k[k, e] + u[k, e]) * SP[k][:x][e] for e in 1:num_A)
        )
        optimize!(SP[k])
        total_obj += objective_value(SP[k])
        for e = 1:num_A
            xk[k, e] = value(SP[k][:x][e])
        end
    end

    # 2. Resolve subproblema trivial nas variáveis binárias y_{ij}
    for e = 1:num_A
        coeff_y = f_arc[e] - sum(d_k[k] * u[k, e] for k in 1:num_K)
        if coeff_y < 0.0
            yk[e] = 1.0
            total_obj += coeff_y
        else
            yk[e] = 0.0
        end
    end

    return total_obj, xk, yk
end

########## Método dos Subgradientes ##########

u = zeros(num_K, num_A)     # multiplicadores >= 0 (restrições <=)
best_LB = -Inf
UB = 300.0                  # chute inicial de limitante superior (ajuste conforme instância)
zeta = 2.0
no_improv = 0
start = time()

println("\n   Relaxação Lagrangeana : Projeto de Rede Multiproduto")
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

    # Subgradiente g[k, e] = x_{ij}^k - d_k * y_{ij}
    g = [xk[k, e] - d_k[k] * yk[e] for k in 1:num_K, e in 1:num_A]
    norm_g = norm(g)

    elapsed = time() - start
    print_iteration(iter, lr_val, best_LB, norm_g, elapsed)

    if norm_g < 1e-5 || zeta < 1e-4
        break
    end

    step = zeta * (UB - lr_val) / (norm_g^2)
    # Projeção em u >= 0
    global u = max.(0.0, u .+ step .* g)
end

println("\nLimitante Dual Lagrangeano (Best LB): ", best_LB)

#A partir do problema, é possível esperar que a solução dada pelo programa não será a mais forte, mas sim, o resultado
# esperado da relaxação linear, tornando posssível se achar o LB com facilidade e a partir dele, posteriormente, achar o UB
# e encontrar a solução ótima do problema.