using JuMP
using HiGHS

# open data file
data = open(ARGS[1], "r")

# reading problem sizes: N (nós), H (hubs candidatos)
s = split(readline(data))
num_N = parse(Int, s[1])
num_H = parse(Int, s[2])

# memory allocation
a = zeros(num_H)                         # custo fixo de abertura do hub a[k]
w = zeros(num_N, num_N)                  # demanda de fluxo entre pares w[i,j]
c = zeros(num_N, num_N, num_H, num_H)    # custo de roteamento c[i,j,k,m]

# reading a[k]
row_a = split(readline(data))
for k = 1:num_H
    a[k] = parse(Float64, row_a[k])
end

# reading w[i,j]
for i = 1:num_N
    row = split(readline(data))
    for j = 1:num_N
        w[i,j] = parse(Float64, row[j])
    end
end

# reading c[i,j,k,m] (para cada par i,j, lê matriz H x H)
for i = 1:num_N, j = 1:num_N
    for k = 1:num_H
        row = split(readline(data))
        for m = 1:num_H
            c[i,j,k,m] = parse(Float64, row[m])
        end
    end
end

########## Dantzig-Wolfe / Geração de Colunas ##########

# Programa Mestre (MP)
MP = Model(HiGHS.Optimizer)
set_silent(MP)

@variable(MP, z_art[i=1:num_N, j=1:num_N] >= 0)
@variable(MP, z_conv >= 0)
@objective(MP, Min, sum(1.0e5 * z_art[i,j] for i = 1:num_N, j = 1:num_N) + 1.0e5 * z_conv)

# Restrições complicantes (3) -> duais u[i,j] livres
@constraint(MP, dem[i=1:num_N, j=1:num_N], z_art[i,j] == w[i,j])

# Restrição de convexidade -> dual mu livre
@constraint(MP, conv, z_conv == 1.0)

# Subproblema Gerador de Colunas (SP)
SP = Model(HiGHS.Optimizer)
set_silent(SP)

@variable(SP, x[i=1:num_N, j=1:num_N, k=1:num_H, m=1:num_H] >= 0)
@variable(SP, y[k=1:num_H], Bin)

# Restrições (2) de acoplamento fluxo-hub
@constraint(SP, cap_hub[i=1:num_N, j=1:num_N, k=1:num_H],
    sum(x[i,j,m,k] for m = 1:num_H if m != k) + sum(x[i,j,k,m] for m = 1:num_H) <= w[i,j] * y[k]
)

println("Iteração | FO Mestre (UB) | Custo Reduzido")
println("------------------------------------------")

iter = 0
while true
    global iter += 1
    optimize!(MP)
    ub = objective_value(MP)
    u = dual.(dem)
    mu = dual(conv)

    @objective(SP, Min,
        sum(a[k] * y[k] for k = 1:num_H) +
        sum((c[i,j,k,m] - u[i,j]) * x[i,j,k,m] for i = 1:num_N, j = 1:num_N, k = 1:num_H, m = 1:num_H) - mu
    )
    optimize!(SP)
    rc = objective_value(SP)

    println(lpad(iter, 8), " | ", round(ub, digits=2), " | ", round(rc, digits=4))

    if rc >= -1.0e-6
        break
    end

    xk = value.(x)
    yk = value.(y)
    custo_col = sum(a[k] * yk[k] for k = 1:num_H) +
                sum(c[i,j,k,m] * xk[i,j,k,m] for i = 1:num_N, j = 1:num_N, k = 1:num_H, m = 1:num_H)

    nova_col = @variable(MP, lower_bound = 0)
    set_objective_coefficient(MP, nova_col, custo_col)

    for i = 1:num_N, j = 1:num_N
        fluxo_ij = sum(xk[i,j,k,m] for k = 1:num_H, m = 1:num_H)
        if fluxo_ij > 0.0
            set_normalized_coefficient(dem[i,j], nova_col, fluxo_ij)
        end
    end
    set_normalized_coefficient(conv, nova_col, 1.0)
end

optimize!(MP)
println("\nPMDW Resolvido! FO ótima (Limitante DW): ", objective_value(MP))