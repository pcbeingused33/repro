# Verificación de O1–O3 (repro 2609.26840). Se ejecuta en la caja, leído por stdin:
#   julia --project=/work - <modo> <tope>      modo ∈ o1 | o3 | o2 ; tope = máx. n·nº monomios
using Quadriceps
using Quadriceps: available, exactness_error
using Printf

modo = ARGS[1]
tope = parse(Float64, ARGS[2])
minimo = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 0.0   # solo celdas con coste > minimo
nmon(d, p) = binomial(p + d, d)

celdas = [(fam, r.d, r.p, r.n) for fam in (:gh, :le) for r in available(fam)]
sort!(celdas, by = c -> c[4] * nmon(c[2], c[3]))
f(fam) = fam ≡ :gh ? ghpos : lepos

println("familia\td\tp\tn\tcoste\tvalor\tsegundos")
for (fam, d, p, n) in celdas
    coste = n * nmon(d, p)
    coste ≤ minimo && continue
    coste > tope &&(println("$fam\t$d\t$p\t$n\t$coste\tOMITIDA\t0"); flush(stdout); continue)
    t = @elapsed begin
        if modo == "o1"
            X, w = f(fam)(d; p = p)
            int = fam ≡ :le ? all(x -> 0 < x < 1, X) : true
            e64 = exactness_error(X, w, p, fam)          # en aritmética Float64, como el test
            v = @sprintf("n=%d minw=%.3e interior=%s err_f64arith=%.3e", size(X, 1), minimum(w), int, e64)
        elseif modo == "o3"
            X, w = f(fam)(d; p = p)                      # regla Float64 de rules.bin
            v = setprecision(BigFloat, 128) do
                @sprintf("%.3e", Float64(exactness_error(BigFloat.(X), BigFloat.(w), p, fam)))
            end
        else # o2: regla de 80 dígitos (rules80.bin), evaluada a 512 bits
            v = setprecision(BigFloat, 512) do
                X, w = f(fam)(BigFloat, d; p = p)
                @sprintf("%.3e prec=%d", Float64(exactness_error(X, w, p, fam)), precision(w[1]))
            end
        end
    end
    println("$fam\t$d\t$p\t$n\t$coste\t$v\t$(round(t, digits = 2))")
    flush(stdout)
end
