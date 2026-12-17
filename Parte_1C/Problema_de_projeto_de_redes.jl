using JuMP
using HiGHS

# Abertura e leitura dos dados do .dat #

data = open(ARGS[1], "r")

n = parse(Int, readline(data))

d = zeros(n)         # nodal balance vector (oferta < 0, demanda > 0)
A = zeros(Int, n, n) # arc existence matrix (1 = arco existe, 0 = não existe)
c = zeros(n, n)      # variable arc cost matrix c[i,j]
f = zeros(n, n)      # fixed opening cost matrix f[i,j]
K = zeros(n, n)      # arc capacity matrix K[i,j]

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

# reading data: variable cost matrix c[i,j]
for i = 1:n
    s = split(readline(data))
    for j = 1:n
        c[i,j] = parse(Float64, s[j])
    end
end

# reading data: fixed cost matrix f[i,j]
for i = 1:n
    s = split(readline(data))
    for j = 1:n
        f[i,j] = parse(Float64, s[j])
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
DFCND = Model(HiGHS.Optimizer)
set_attribute(DFCND, "threads", 1)
set_attribute(DFCND, "simplex_strategy", 1)

# Variaveis #
@variable(DFCND, p[i=1:n])                              # potenciais nodais (livres)
@variable(DFCND, u[i=1:n, j=1:n; A[i,j] == 1] >= 0)     # duais de x[i,j] <= K[i,j]*y[i,j]
@variable(DFCND, mu[i=1:n, j=1:n; A[i,j] == 1] >= 0)    # duais de y[i,j] <= 1

# Funcao objetivo #
@objective(DFCND, Max, ( sum(d[i] * p[i] for i = 1:n) - sum(mu[i,j] for i = 1:n, j = 1:n if A[i,j] == 1) ) )

# constraints: dual constraints associated with x[i,j]
@constraint(DFCND, rd1[i=1:n, j=1:n; A[i,j] == 1],
    ( p[j] - p[i] - u[i,j] <= c[i,j] )
)

# constraints: dual constraints associated with y[i,j]
@constraint(DFCND, rd2[i=1:n, j=1:n; A[i,j] == 1],
    ( K[i,j] * u[i,j] - mu[i,j] <= f[i,j] )
)

# Resolvendo... #
optimize!(DFCND)

# Print dos resultados #
print("DFCND Resolvido! FO ótima DFCND: ")
println(objective_value(DFCND))
for i = 1:n
    println("p[", i, "] = ", value(p[i]))
end