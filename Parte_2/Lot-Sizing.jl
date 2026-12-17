###################################################
# Decomposição de Dantzig-Wolfe - Lot-Sizing Capacitado
# Baseado no padrão de código da disciplina ENP-012
###################################################

using JuMP
using HiGHS

# open data file
data = open(ARGS[1], "r")

# reading problem sizes: I (produtos), T (períodos), K (recursos)
s = split(readline(data))
num_I = parse(Int, s[1])
num_T = parse(Int, s[2])
num_K = parse(Int, s[3])
M_big = parse(Float64, s[4])

# memory allocation
p     = zeros(num_I, num_T)        # custo unitário de produção p[i,t]
f     = zeros(num_I, num_T)        # custo fixo de setup f[i,t]
h     = zeros(num_I, num_T)        # custo de estoque h[i,t]
d     = zeros(num_I, num_T)        # demanda d[i,t]
alpha = zeros(num_I, num_K)        # consumo variável de recurso alpha[i,k]
beta  = zeros(num_I, num_K)        # consumo fixo (setup) de recurso beta[i,k]
L     = zeros(num_T, num_K)        # capacidade disponível L[t,k]

# reading p[i,t]
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T p[i,t] = parse(Float64, row[t]) end
end
# reading f[i,t]
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T f[i,t] = parse(Float64, row[t]) end
end
# reading h[i,t]
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T h[i,t] = parse(Float64, row[t]) end
end
# reading d[i,t]
for i = 1:num_I
    row = split(readline(data))
    for t = 1:num_T d[i,t] = parse(Float64, row[t]) end
end
# reading alpha[i,k]
for i = 1:num_I
    row = split(readline(data))
    for k = 1:num_K alpha[i,k] = parse(Float64, row[k]) end
end
# reading beta[i,k]
for i = 1:num_I
    row = split(readline(data))
    for k = 1:num_K beta[i,k] = parse(Float64, row[k]) end
end
# reading L[t,k]
for t = 1:num_T
    row = split(readline(data))
    for k = 1:num_K L[t,k] = parse(Float64, row[k]) end
end

########## Dantzig-Wolfe / Geração de Colunas ##########

# Programa Mestre (MP)
MP = Model(HiGHS.Optimizer)
set_silent(MP)

@variable(MP, z_art[i=1:num_I] >= 0)
@objective(MP, Min, sum(1.0e5 * z_art[i] for i = 1:num_I))

# Restrições complicantes (2.9) e de convexidade
@constraint(MP, cap[t=1:num_T, k=1:num_K], 0.0 <= L[t,k])
@constraint(MP, conv[i=1:num_I], z_art[i] == 1.0)

# Subproblemas (um por produto i)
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

println("Iteração | FO Mestre (UB) | Menor Custo Reduzido")
println("------------------------------------------------")

iter = 0
while true
    global iter += 1
    optimize!(MP)
    ub = objective_value(MP)
    u = dual.(cap)
    mu = dual.(conv)

    min_rc = 0.0
    colunas_adicionadas = 0

    for i = 1:num_I
        @objective(SP[i], Min,
            sum((p[i,t] - sum(alpha[i,k] * u[t,k] for k = 1:num_K)) * SP[i][:x][t] +
                (f[i,t] - sum(beta[i,k]  * u[t,k] for k = 1:num_K)) * SP[i][:y][t] +
                h[i,t] * SP[i][:s][t] for t = 1:num_T) - mu[i]
        )
        optimize!(SP[i])
        rc = objective_value(SP[i])
        min_rc = min(min_rc, rc)

        if rc < -1.0e-6
            xk = value.(SP[i][:x])
            yk = value.(SP[i][:y])
            sk = value.(SP[i][:s])

            custo_col = sum(p[i,t]*xk[t] + f[i,t]*yk[t] + h[i,t]*sk[t] for t = 1:num_T)
            nova_col = @variable(MP, lower_bound = 0)
            set_objective_coefficient(MP, nova_col, custo_col)

            for t = 1:num_T, k = 1:num_K
                uso = alpha[i,k]*xk[t] + beta[i,k]*yk[t]
                if uso > 0.0
                    set_normalized_coefficient(cap[t,k], nova_col, uso)
                end
            end
            set_normalized_coefficient(conv[i], nova_col, 1.0)
            colunas_adicionadas += 1
        end
    end

    println(lpad(iter, 8), " | ", round(ub, digits=2), " | ", round(min_rc, digits=4))
    if colunas_adicionadas == 0
        break
    end
end

optimize!(MP)
println("\nPMDW Resolvido! FO ótima (Limitante DW): ", objective_value(MP))