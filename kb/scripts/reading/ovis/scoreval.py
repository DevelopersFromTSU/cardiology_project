# счёт по 24 контрольным картинкам (вся разметка сверена глазами): python scoreval.py ovis4 ovis5 [-v]; строка верна, если текст совпал дословно (пробелы и вид букв-двойников не в счёт)
import sys,json,re,collections
import spotlib as S
TW=str.maketrans('AaBCcEeHKMOoPpTXxykuI','АаВСсЕеНКМОоРрТХхукиІ'); one=lambda t:re.sub(r'\s+','',re.sub('[▪●▫■]','•',t)).translate(TW).replace('–','-').replace('—','-'); nm=lambda t:re.sub('^[•-]','',one(t))
ar=lambda q:max(1,(q[2]-q[0])*(q[3]-q[1])); it=lambda q,b:max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1])); SET=next((x[4:] for x in sys.argv if x.startswith('set=')),'val'); V=[json.loads(l) for l in open(S.R/f'work/reading/spot_train/{SET}.jsonl',encoding='utf-8') if l.strip()]; res={}
for n in [x for x in sys.argv[1:] if x!='-v' and not x.startswith('set=')]:
    D=json.loads((S.R/f'work/reading/{SET}_{n}.json').read_text(encoding='utf-8')); c=collections.Counter(); bad=[]
    for p in V:
        if p['file'] not in D: continue
        L=[(t,q) for b in S.parse('ovis',D[p['file']]['raw'],*D[p['file']]['size']) for t,q in b if t.strip()]; used=set()
        for t,q in (l for b in p['blocks'] for l in b):
            K=[(one(u)==one(t),nm(u)==nm(t),it(q,z)/(ar(q)+ar(z)-it(q,z)),i) for i,(u,z) in enumerate(L) if i not in used and it(q,z)>.3*min(ar(q),ar(z))]; m=max(K,default=None); c['строк']+=1
            if not m: c['пропущено']+=1; bad.append((p['file'],t,None)); continue
            used.add(m[3]); k='верно' if m[0] else 'потерян маркер' if m[1] else 'ошибка чтения'; c[k]+=1
            if not m[0]: bad.append((p['file'],t,L[m[3]][0]))
        c['лишних']+=len(L)-len(used)
        for i,(u,z) in enumerate(L):
            if i not in used: bad.append((p['file'],None,u))
    res[n]=bad; print(n,'картинок',len(D),dict(c),'верно %',round(100*c['верно']/max(1,c['строк']),1))
if '-v' in sys.argv:
    a,b=list(res)[:2]; A,B=set(res[a]),set(res[b]); print('ошибается только',a); [print('  ',*x,sep=' | ') for x in sorted(A-B,key=str)]; print('ошибается только',b); [print('  ',*x,sep=' | ') for x in sorted(B-A,key=str)]; print('обе',len(A&B)); [print('  ',*x,sep=' | ') for x in sorted(A&B,key=str)]
