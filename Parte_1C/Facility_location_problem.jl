using JuMP
using HiGHS

# Abertura e leitura dos dados do .dat #

data = open(ARGS[1], "r")

s = split(readline(data))
m = parse(Int, s[1])
n = parse(Int, s[2])

f = zeros(m)
c = zeros(m, n)

for i = 1:m
    f[i] = parse(Float64, readline(data))
end

for i = 1:m
    s = split(readline(data))
    for j = 1:n
        c[i,j] = parse(Float64, s[j])
    end
end

# Fim da leitura dos dados do .dat #

# Modelo HiGHS #
DLP = Model(HiGHS.Optimizer)
set_attribute(DLP, "threads", 1)
set_attribute(DLP, "simplex_strategy", 1)

# Variaveis #
@variable(DLP, v[j=1:n])                # livre (associada a restricao sum_i x[i,j] == 1)
@variable(DLP, w[i=1:m, j=1:n] >= 0)    # >= 0 (associada a restricao x[i,j] <= y[i])
@variable(DLP, mu[i=1:m] >= 0)          # >= 0 (associada a restricao y[i] <= 1)

# Funcao objetivo #

@objective(DLP, Max, ( sum(v[j] for j = 1:n) - sum(mu[i] for i = 1:m) ) )

# Restricoes #

@constraint(DLP, rd1[i=1:m, j=1:n], ( v[j] - w[i,j] <= c[i,j] ) ) # Dual de x[i, j]

@constraint(DLP, rd2[i=1:m], ( sum(w[i,j] for j = 1:n) - mu[i] <= f[i] ) ) # Dual de y[i]

# Resolvendo... #
optimize!(DLP)

# Print dos resultados #

print("DLP Resolvido! FO ótima DLP: ")
println(objective_value(DLP))
for j = 1:n
    println("v[", j, "] = ", value(v[j]))
end