###################################################
# Decomposição de Dantzig-Wolfe - Bloco-Diagonal Generalizado
# Baseado no padrão de código da disciplina ENP-012
###################################################

using JuMP
using HiGHS

# open data file
data = open(ARGS[1], "r")

# reading problem sizes: r (blocos), m (restrições acopladas), n_k (vars por bloco), p_k (restrições locais por bloco)
s = split(readline(data))
r   = parse(Int, s[1])
m   = parse(Int, s[2])
n_k = parse(Int, s[3])
p_k = parse(Int, s[4])

# memory allocation
b    = zeros(m)
c    = [zeros(n_k) for k = 1:r]
x_up = [zeros(n_k) for k = 1:r]
A    = [zeros(m, n_k) for k = 1:r]
E    = [zeros(p_k, n_k) for k = 1:r]
f    = [zeros(p_k) for k = 1:r]

# reading vector b (lado direito das restrições complicantes)
row_b = split(readline(data))
for i = 1:m
    b[i] = parse(Float64, row_b[i])
end

# reading block data k = 1..r
for k = 1:r
    # c[k]
    row = split(readline(data))
    for j = 1:n_k c[k][j] = parse(Float64, row[j]) end

    # x_up[k]
    row = split(readline(data))
    for j = 1:n_k x_up[k][j] = parse(Float64, row[j]) end

    # A[k] (m x n_k)
    for i = 1:m
        row = split(readline(data))
        for j = 1:n_k A[k][i,j] = parse(Float64, row[j]) end
    end

    # E[k] (p_k x n_k)
    for i = 1:p_k
        row = split(readline(data))
        for j = 1:n_k E[k][i,j] = parse(Float64, row[j]) end
    end

    # f[k]
    row = split(readline(data))
    for i = 1:p_k f[k][i] = parse(Float64, row[i]) end
end

########## Dantzig-Wolfe / Geração de Colunas ##########

# Programa Mestre (MP)
MP = Model(HiGHS.Optimizer)
set_silent(MP)

@variable(MP, z_art_pos[i=1:m] >= 0)
@variable(MP, z_art_neg[i=1:m] >= 0)
@variable(MP, z_conv[k=1:r] >= 0)

@objective(MP, Min,
    sum(1.0e5 * (z_art_pos[i] + z_art_neg[i]) for i = 1:m) +
    sum(1.0e5 * z_conv[k] for k = 1:r)
)

# Restrições complicantes (2.8) -> duais pi[i] livres
@constraint(MP, acop[i=1:m], z_art_pos[i] - z_art_neg[i] == b[i])

# Restrições de convexidade -> duais mu[k] livres
@constraint(MP, conv[k=1:r], z_conv[k] == 1.0)

# Subproblemas Geradores de Colunas (SP[k] para k = 1..r)
SP = [Model(HiGHS.Optimizer) for k = 1:r]
for k = 1:r
    set_silent(SP[k])
    @variable(SP[k], 0.0 <= x[j=1:n_k] <= x_up[k][j])
    @constraint(SP[k], local_eq[i=1:p_k], sum(E[k][i,j] * x[j] for j = 1:n_k) == f[k][i])
end

println("Iteração | FO Mestre (UB) | Menor Custo Reduzido")
println("------------------------------------------------")

iter = 0
while true
    global iter += 1
    optimize!(MP)
    ub = objective_value(MP)
    pi_dual = dual.(acop)
    mu_dual = dual.(conv)

    min_rc = 0.0
    colunas_adicionadas = 0

    for k = 1:r
        c_red = c[k] - A[k]' * pi_dual
        @objective(SP[k], Min, sum(c_red[j] * SP[k][:x][j] for j = 1:n_k) - mu_dual[k])
        optimize!(SP[k])
        rc = objective_value(SP[k])
        min_rc = min(min_rc, rc)

        if rc < -1.0e-6
            xk = value.(SP[k][:x])
            custo_col = sum(c[k][j] * xk[j] for j = 1:n_k)
            col_A = A[k] * xk

            nova_col = @variable(MP, lower_bound = 0)
            set_objective_coefficient(MP, nova_col, custo_col)

            for i = 1:m
                if abs(col_A[i]) > 1.0e-12
                    set_normalized_coefficient(acop[i], nova_col, col_A[i])
                end
            end
            set_normalized_coefficient(conv[k], nova_col, 1.0)
            colunas_adicionadas += 1
        end
    end

    println(lpad(iter, 8), " | ", round(ub, digits=2), " | ", round(min_rc, digits=4))
    if colunas_adicionadas == 0
        break
    end
end

optimize!(MP)
println("\nPMDW Resolvido! FO ótima (Dantzig-Wolfe): ", objective_value(MP))