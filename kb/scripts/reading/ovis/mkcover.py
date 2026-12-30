# добор строк, не попавших в случайную нарезку: python mkcover.py <зерно> 101 102 103  -> spot_train/<зерно>.jsonl; окна строятся вокруг каждой непопавшей строки
import sys,json,random,io
from PIL import Image
import mktrain as M,numpy as np
it=lambda q,b:max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1])); ar=lambda q:(q[2]-q[0])*(q[3]-q[1]); nf=0
O=int(sys.argv[1]); r=random.Random(O); one=M.one; T=set()
for z in sys.argv[2:]: T|={(p.get('src'),l[0]) for x in open(M.OUT/f'{z}.jsonl',encoding='utf-8') for p in [json.loads(x)] for b in p['blocks'] for l in b}
T={t for _,t in T}; D=[]; left=[]
for i,p in enumerate(json.loads((M.O/'labels.json').read_text(encoding='utf-8'))):
    if p['val']: continue
    need={one(t) for b in p['blocks'] for t,_,ok in b if ok and one(t)}-T
    if not need: continue
    im=Image.open(p['file']).convert('RGB'); W,H=p['size']; assert im.size==(W,H) or abs(im.width-W)<2,(i,im.size,W,H); got=set()
    for t in sorted(need):
        if t in got: continue
        q0=next(q for b in p['blocks'] for s,q,ok in b if one(s)==t); best=None
        for k in range(400):                                        # сначала большие окна, потом всё меньше
            f=.7*(1-k/400)**1.5+.02; a,b=r.uniform(.4,1)*f*W+q0[2]-q0[0]+12,r.uniform(.4,1)*f*H+q0[3]-q0[1]+12; x=q0[2]+6-a+r.random()*(a-(q0[2]-q0[0])-12); y=q0[3]+6-b+r.random()*(b-(q0[3]-q0[1])-12)
            class F:                                                # окно задано: тот же код расширения, что и при обычной нарезке
                v=iter([a,b,x,y]); uniform=staticmethod(lambda *_:next(F.v)); random=staticmethod(r.random)
            u=p if k<250 else {**p,'bad':[]}                        # вплотную к закрытому участку: участок закрасим фоном
            w=M.window(F,u,False) if k<250 or not any(it(q0,z)>.04*ar(q0) for z in p['bad']) else None
            if w and k>=250 and any(it(q,z)>.04*ar(q) for b_ in p['blocks'] for _,q,_ in b_ for z in p['bad'] if it(q,w)): w=None
            if w: best=w; break
        if not best: left.append((i,t)); continue
        fill=[z for z in p['bad'] if it(z,best)]
        G=[[[one(s),q] for s,q in b if s.strip()] for b in M.cut(p,best)]; G=[b for b in G if b]; got|={s for b in G for s,_ in b}
        c=im
        if fill:
            c=im.copy()
            for z in fill:
                z=[max(0,int(z[0])-1),max(0,int(z[1])-1),min(im.width,int(z[2])+2),min(im.height,int(z[3])+2)]; e=np.asarray(im.crop(z)); e=np.concatenate([e[0],e[-1],e[:,0],e[:,-1]]); c.paste(tuple(int(v) for v in np.median(e,0)),z)
            nf+=1
        c=c.crop(best); n=f'{O}_real_{len(D):05}.png'
        if r.random()<.3: h=io.BytesIO(); c.save(h,'JPEG',quality=r.randint(35,80)); c=Image.open(io.BytesIO(h.getvalue())).convert('RGB')
        c.save(M.OUT/n); D.append({'file':n,'kind':'real','size':c.size,'blocks':[[[s,[round(v,1) for v in q]] for s,q in b] for b in G]})
(M.OUT/f'{O}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print('примеров',len(D),'строк',sum(len(b) for x in D for b in x['blocks']),'с закрашенным участком',nf,'не удалось',len(left),left[:10])
