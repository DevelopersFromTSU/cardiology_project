# счёт: блоки, как их выделила сама модель (без RF-DETR); строки, разложенные по рамкам эталона; python scorespot.py paddle|ovis <имя> [-v]
import sys,json,collections,re
import spotlib as S, eval_five_steps as E, text_repair as tr
kind,name=sys.argv[1:3]; bare=tr.bare; D=json.loads((S.R/f'work/reading/spot_{name}.json').read_text(encoding='utf-8')); G=[g for L in E.GOLD.values() for g in L if g['book']+'|'+g['fig'] in D]; c=collections.Counter(); bad=[]; ar=lambda q:max(1,(q[2]-q[0])*(q[3]-q[1])); it=lambda q,b:max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1]))
def join(L):
    r=[]
    for t,q in sorted(L,key=lambda x:x[1][1]+x[1][3]):
        y=(q[1]+q[3])/2
        if r and r[-1][0][1][1]<y<r[-1][0][1][3]: r[-1].append((t,q))
        else: r.append([(t,q)])
    return '\n'.join(' '.join(t for t,_ in sorted(x,key=lambda z:z[1][0])) for x in r)
X={k:S.parse(kind,v['raw'],*v['size']) for k,v in D.items()}
for g in G:
    k=g['book']+'|'+g['fig']; t=bare(g['text']); own={bare(join(b)) for b in X[k]}; A=join([(s,q) for b in X[k] for s,q in b if it(q,g['box'])>.5*ar(q)]); al=bare(' '.join(s for b in X[k] for s,_ in b)); w=[bare(z) for z in re.findall(r'[\w<>≤≥%+/.,-]+',g['text']) if re.search(r'\w',z)]
    c['блок выделила и прочитала сама']+=t in own; c['строки в рамке эталона прочитаны верно']+=bare(A)==t; c['все слова есть на рисунке']+=all(z in al for z in w); c['не нашла совсем']+=not A.strip()
    if bare(A)!=t: bad.append((g['text'],A))
print(name,'рисунков',len(D),'эталон',len(G),dict(c),'| оборвались',sum(v['tokens']>=(3190 if kind=='paddle' else 4490) for v in D.values()),'| с на рисунок',round(sum(v['sec'] for v in D.values())/len(D)))
if '-v' in sys.argv: [print('   ',repr(a[:70]),'|',repr(b[:70])) for a,b in bad[:40]]
