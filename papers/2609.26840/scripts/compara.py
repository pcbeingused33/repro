"""Compara logs/05_o3.tsv y logs/06_o2*.tsv con logs/tablas_articulo.tsv (uso: python3 -I compara.py <dir>)."""
import csv, sys, os, glob

D = sys.argv[1]
def lee(path):
    with open(path) as fh:
        return [r for r in csv.DictReader(fh, delimiter='\t')]

art = {(r['family'], int(r['d']), int(r['p'])): r for r in lee(os.path.join(D, 'tablas_articulo.tsv'))}

# O3: reglas Float64 evaluadas a 128 bits; cotas §A.5: GH ≤ 1.1e-15, Le ≤ 4e-17 (p > 1)
o3 = [r for r in lee(os.path.join(D, '05_o3.tsv')) if r['valor'] != 'OMITIDA']
print(f"O3: {len(o3)} celdas medidas")
for fam, cota in (('gh', 1.1e-15), ('le', 4e-17)):
    rs = [r for r in o3 if r['familia'] == fam and int(r['p']) > 1]
    vals = sorted(((float(r['valor']), r['d'], r['p'], r['n']) for r in rs), reverse=True)
    fuera = [v for v in vals if v[0] > cota]
    print(f"  {fam}: {len(rs)} celdas p>1, max={vals[0]}, min={vals[-1]}, por encima de {cota}: {len(fuera)}")
    for v in fuera:
        print(f"     {fam} d={v[1]} p={v[2]} n={v[3]} err={v[0]:.3e}")

# O2: reglas de 80 dígitos evaluadas a 512 bits frente a la columna rel.err
o2 = []
for p in sorted(glob.glob(os.path.join(D, '06_o2*.tsv'))):
    o2 += [r for r in lee(p) if r.get('valor') and r['valor'] != 'OMITIDA']
vistos = {}
for r in o2:
    vistos[(r['familia'], int(r['d']), int(r['p']))] = r
print(f"O2: {len(vistos)} celdas medidas")
ok = mal = 0
for k, r in sorted(vistos.items()):
    a = art.get(k)
    got = float(r['valor'].split()[0])
    pub = float(a['relerr80'])
    nart = int(a['N'])
    if pub == 0 and got == 0:
        ok += 1; continue
    ratio = got / pub if pub else float('inf')
    misma = nart == int(r['n'])
    if 1 / 1.5 <= ratio <= 1.5:
        ok += 1
    else:
        mal += 1
        print(f"  {k} N_art={nart} N_cod={r['n']} {'(regla distinta)' if not misma else ''} publicado={pub:.1e} obtenido={got:.3e} ratio={ratio:.2f}")
print(f"  dentro de factor 1.5: {ok}; fuera: {mal}")
for fam, cota in (('gh', 9.3e-69), ('le', 7.2e-70)):
    vals = [float(r['valor'].split()[0]) for k, r in vistos.items() if k[0] == fam]
    if vals:
        print(f"  {fam}: max medido {max(vals):.3e} (cota del artículo {cota})")
