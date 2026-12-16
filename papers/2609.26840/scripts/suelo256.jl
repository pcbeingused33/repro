# ¿Los rel.err publicados ≈1e-78 son el suelo de evaluar a 256 bits? Regla de 80 dígitos cargada a 512
# bits y evaluada a 512 y a 256 bits (los datos se redondean a 256 bits en el segundo caso).
using Quadriceps
using Quadriceps: exactness_error
using Printf
println("familia\td\tp\terr512\terr256")
for (fam, d, p) in ((:le, 2, 9), (:le, 2, 17), (:le, 2, 21), (:le, 2, 29), (:gh, 2, 11), (:gh, 3, 11), (:le, 3, 29))
    f = fam ≡ :gh ? ghpos : lepos
    X, w = setprecision(() -> f(BigFloat, d; p = p), BigFloat, 512)
    e512 = setprecision(() -> exactness_error(X, w, p, fam), BigFloat, 512)
    e256 = setprecision(BigFloat, 256) do
        exactness_error(BigFloat.(X), BigFloat.(w), p, fam)
    end
    @printf("%s\t%d\t%d\t%.3e\t%.3e\n", fam, d, p, Float64(e512), Float64(e256))
end
