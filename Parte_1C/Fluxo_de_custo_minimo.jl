using JuMP
using HiGHS

# Abertura e leitura dos dados do .dat #

data = open(ARGS[1], "r")

n = parse(Int, readline(data))

d = zeros(n)         # nodal balance vector (oferta < 0, demanda > 0)
A = zeros(Int, n, n) # arc existence matrix (1 = arco existe, 0 = não existe)
c = zeros(n, n)      # arc cost matrix c[i,j]
K = zeros(n, n)      # arc capacity matrix K[i,j] (-1 = capacidade infinita)

# reading data: nodal balances d[i]
for i = 1:n
    d[i] = parse(Float64, readline(data))
end

# reading data: arc existence matrix A[i,j]
for i = 1:n
    s = split(readline(data))
    for j = 1:n
        A[i,j] = parse(Int, s[j])
    end
end

# reading data: arc cost matrix c[i,j]
for i = 1:n
    s = split(readline(data))
    for j = 1:n
        c[i,j] = parse(Float64, s[j])
    end
end

# reading data: arc capacity matrix K[i,j]
for i = 1:n
    s = split(readline(data))
    for j = 1:n
        K[i,j] = parse(Float64, s[j])
    end
end

# Fim da leitura dos dados do .dat #

# Modelo HiGHS #

PDT = Model(HiGHS.Optimizer)
set_attribute(PDT, "threads", 1)
set_attribute(PDT, "simplex_strategy", 1)

# decision variables
@variable(PDT, p[i=1:n])                                         # potenciais nodais (livres)
@variable(PDT, u[i=1:n, j=1:n; A[i,j] == 1 && K[i,j] >= 0] >= 0) # duais de capacidade (apenas se K >= 0)

# objective function
@objective(PDT, Max, ( sum(d[i] * p[i] for i = 1:n) - sum(K[i,j] * u[i,j] for i = 1:n, j = 1:n if A[i,j] == 1 && K[i,j] >= 0) ) )

# constraints: arcos sem limite de capacidade (K < 0 -> u[i,j] = 0)
@constraint(PDT, rd_uncap[i=1:n, j=1:n; A[i,j] == 1 && K[i,j] < 0],
    ( p[j] - p[i] <= c[i,j] )
)

# constraints: arcos com capacidade finita (K >= 0 -> u[i,j] >= 0)
@constraint(PDT, rd_cap[i=1:n, j=1:n; A[i,j] == 1 && K[i,j] >= 0],
    ( p[j] - p[i] - u[i,j] <= c[i,j] )
)

# Resolvendo... #
optimize!(PDT)

# Print dos resultados #

print("PDT Resolvido! FO ótima: ")
println(objective_value(PDT))
for i = 1:n
    println("p[", i, "] = ", value(p[i]))
end