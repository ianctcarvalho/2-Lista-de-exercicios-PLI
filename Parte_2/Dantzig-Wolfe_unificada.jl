using JuMP
using HiGHS

data = open(ARGS[1], "r")

# Cabeçalho: r (blocos), m (restrições complicantes)
s = split(readline(data))
r = parse(Int, s[1])
m = parse(Int, s[2])

# Lado direito e sentido das restrições complicantes (-1: <=, 0: ==, 1: >=)
b = zeros(m)
sense_m = zeros(Int, m)
for i = 1:m
    row = split(readline(data))
    b[i] = parse(Float64, row[1])
    sense_m[i] = parse(Int, row[2])
end

# Estruturas por bloco k = 1..r
n_k = zeros(Int, r)
p_k = zeros(Int, r)
c = Vector{Vector{Float64}}(undef, r)
A = Vector{Matrix{Float64}}(undef, r)
E = Vector{Matrix{Float64}}(undef, r)
f = Vector{Vector{Float64}}(undef, r)
sense_k = Vector{Vector{Int}}(undef, r)

for k = 1:r
    dims = split(readline(data))
    n_k[k] = parse(Int, dims[1])
    p_k[k] = parse(Int, dims[2])

    c[k] = [parse(Float64, val) for val in split(readline(data))]

    A[k] = zeros(m, n_k[k])
    for i = 1:m
        row = split(readline(data))
        for j = 1:n_k[k] A[k][i,j] = parse(Float64, row[j]) end
    end

    E[k] = zeros(p_k[k], n_k[k])
    f[k] = zeros(p_k[k])
    sense_k[k] = zeros(Int, p_k[k])
    for i = 1:p_k[k]
        row = split(readline(data))
        for j = 1:n_k[k] E[k][i,j] = parse(Float64, row[j]) end
        f[k][i] = parse(Float64, row[n_k[k] + 1])
        sense_k[k][i] = parse(Int, row[n_k[k] + 2])
    end
end

########## Programa Mestre (MP) e Subproblemas (SP) ##########

MP = Model(HiGHS.Optimizer)
set_silent(MP)

@variable(MP, z_art_pos[i=1:m] >= 0)
@variable(MP, z_art_neg[i=1:m] >= 0)
@variable(MP, z_conv[k=1:r] >= 0)

@objective(MP, Min,
    sum(1.0e5 * (z_art_pos[i] + z_art_neg[i]) for i = 1:m) +
    sum(1.0e5 * z_conv[k] for k = 1:r)
)

acop = Vector{ConstraintRef}(undef, m)
for i = 1:m
    if sense_m[i] == -1
        acop[i] = @constraint(MP, z_art_pos[i] - z_art_neg[i] <= b[i])
    else
        acop[i] = @constraint(MP, z_art_pos[i] - z_art_neg[i] == b[i])
    end
end

@constraint(MP, conv[k=1:r], z_conv[k] == 1.0)

SP = [Model(HiGHS.Optimizer) for k = 1:r]
for k = 1:r
    set_silent(SP[k])
    @variable(SP[k], x[j=1:n_k[k]] >= 0)
    for i = 1:p_k[k]
        if sense_k[k][i] == -1
            @constraint(SP[k], sum(E[k][i,j] * x[j] for j = 1:n_k[k]) <= f[k][i])
        else
            @constraint(SP[k], sum(E[k][i,j] * x[j] for j = 1:n_k[k]) == f[k][i])
        end
    end
end

println("Iteração | FO Mestre (UB) | Menor Custo Reduzido")
println("------------------------------------------------")

iter = 0
while true
    global iter += 1
    optimize!(MP)
    ub = objective_value(MP)
    pi_dual = [dual(acop[i]) for i = 1:m]
    mu_dual = dual.(conv)

    min_rc = 0.0
    colunas_adicionadas = 0

    for k = 1:r
        c_red = c[k] - A[k]' * pi_dual
        @objective(SP[k], Min, sum(c_red[j] * SP[k][:x][j] for j = 1:n_k[k]) - mu_dual[k])
        optimize!(SP[k])
        rc = objective_value(SP[k])
        min_rc = min(min_rc, rc)

        if rc < -1.0e-6
            xk = value.(SP[k][:x])
            custo_col = sum(c[k][j] * xk[j] for j = 1:n_k[k])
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

    println(lpad(iter, 8), " | ", round(ub, digits=4), " | ", round(min_rc, digits=4))
    if colunas_adicionadas == 0
        break
    end
end

optimize!(MP)
println("\nPMDW Resolvido! FO ótima: ", objective_value(MP))