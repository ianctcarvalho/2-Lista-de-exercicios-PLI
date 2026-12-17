using JuMP
using HiGHS

# Abertura e leitura dos dados do .dat #

data = open(ARGS[1], "r")

# m (agentes/máquinas), n (tarefas)
s = split(readline(data))
m = parse(Int, s[1])
n = parse(Int, s[2])

b = zeros(m)       # agent capacity vector b[i]
c = zeros(m, n)    # assignment cost matrix c[i,j]
a = zeros(m, n)    # resource consumption matrix a[i,j]

# capacidade dos agentes b[i]
for i = 1:m
    b[i] = parse(Float64, readline(data))
end

# custo atribuido c[i,j]
for i = 1:m
    s = split(readline(data))
    for j = 1:n
        c[i,j] = parse(Float64, s[j])
    end
end

# consumo de recursos a[i,j]
for i = 1:m
    s = split(readline(data))
    for j = 1:n
        a[i,j] = parse(Float64, s[j])
    end
end

# Fim da leitura dos dados do .dat #

# Modelo HiGHS #
DGAP = Model(HiGHS.Optimizer)
set_attribute(DGAP, "threads", 1)
set_attribute(DGAP, "simplex_strategy", 1)

# Variaveis #
@variable(DGAP, v[j=1:n])          # livre (associada a sum_i x[i,j] == 1)
@variable(DGAP, u[i=1:m] >= 0)     # >= 0 (associada a sum_j a[i,j]*x[i,j] <= b[i])

# Funcao objetivo #
@objective(DGAP, Max, ( sum(v[j] for j = 1:n) - sum(b[i] * u[i] for i = 1:m) ) )

# Restricao #
@constraint(DGAP, rd1[i=1:m, j=1:n], ( v[j] - a[i,j] * u[i] <= c[i,j] ) )

# Resolvendo... #
optimize!(DGAP)

# Print dos resultados #
print("DGAP Resolvido! FO ótima DGAP: ")
println(objective_value(DGAP))
for j = 1:n
    println("v[", j, "] = ", value(v[j]))
end
for i = 1:m
    println("u[", i, "] = ", value(u[i]))
end