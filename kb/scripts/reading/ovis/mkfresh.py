# новая проверка: куски страниц из 22 других книг (в обучении только страницы 10 основных), точный текст – из PDF: python mkfresh.py <сколько> -> spot_train/fresh.jsonl
import os,sys,json,re,random,collections
from pathlib import Path
import mktypes as T, mktrain as mk, mklines as ml, normtrain as N, pymupdf
n=int(sys.argv[1]); r=random.Random(2026); docs=[d for d in (pymupdf.open(p) for p in sorted(Path(os.environ.get('RKO_BOOKS',mk.R/'work/rko_books')).glob('*.pdf'))) if len(d)>30]; ml.SKIP=getattr(mk,'SKIP',None) or set()
KEY=re.compile(r'\*\*|II[abаб]|(?<![А-Яа-я])(ББ|ААТ|ААП|БРА|иАПФ|АМКР|ПОАК|ЧСС|САД|ФВ|ЛЖ)(?![а-я])|мг/|мг '); D=[]; c=collections.Counter(); seen=set()
while len(D)<n and c['попыток']<6000:
    c['попыток']+=1; k=r.randrange(10**9); s=ml.page(random.Random(k),docs,groups=True)
    if not s: continue
    im,G=s; G=[[[N.fix(ml.one(t)),q] for t,q in b if t.strip()] for b in G]; G=[b for b in G if b]; A=[t for b in G for t,_ in b]; t=' '.join(A)
    if re.search(r'[\ue000-\uf8ff\ufffd]',t): c['знаки шрифта']+=1; continue
    if len(re.findall('[A-Za-z]',t))>.35*len(t) or len(re.findall(r'\d{4};\d',t))>1: c['литература']+=1; continue
    if len(KEY.findall(t))<3 or t[:60] in seen: c['мало сокращений']+=1; continue
    if any(q[0]<0 or q[1]<0 or q[2]>im.width or q[3]>im.height for b in G for _,q in b): continue
    if c['книга '+str(k%1)]<0: continue
    seen.add(t[:60]); im=T.blur(r,im,G) if r.random()<.6 else im; nm=f'fresh_{len(D):03}.png'; im.save(mk.OUT/nm); D.append({'file':nm,'kind':'fresh','size':im.size,'blocks':[[[t,[round(float(v),1) for v in q]] for t,q in b] for b in G]})
(mk.OUT/'fresh.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in D),encoding='utf-8'); X=' '.join(l[0] for p in D for b in p['blocks'] for l in b); print(len(D),'строк',sum(len(b) for p in D for b in p['blocks']),dict(c)); print({w:len(re.findall(w,X)) for w in ('IIa','IIb','ББ',r'\*\*','²|³')})
