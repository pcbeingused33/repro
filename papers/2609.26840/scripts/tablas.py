import re,sys
txt=open(sys.argv[1]).read().split('\n')
out=[];fam=None;d=None
for l in txt:
    if l.startswith('𝑝 𝑁 𝜌 rel.err. Mö sym'): fam='gh'
    if l.startswith('𝑝 𝑁 𝜌 rel.err. Mö pair'): fam='le'
    m=re.match(r'𝑑 =(\d)',l)
    if m: d=int(m.group(1)); continue
    if fam and d:
        f=l.split()
        if len(f)>=8 and all(re.fullmatch(r'[\d.e\-—*]+',x) or x.isalpha() or x=='—' or x.endswith('*') for x in f[:8]) and f[0].isdigit():
            out.append((fam,d,int(f[0]),int(f[1]),f[2],f[3],f[4],f[5],f[6],f[7]))
    if l.startswith('Table2'): break
print('family\td\tp\tN\trho\trelerr80\tmoller\tfloor\tprev\tsrc')
for r in out: print('\t'.join(map(str,r)))
print(len(out),file=sys.stderr)
