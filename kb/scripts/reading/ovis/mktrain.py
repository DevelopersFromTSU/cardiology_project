# большой набор «найти и прочитать строки» для Paddle и OvisOCR3. Пример: картинка + блоки, в блоке строки [текст, рамка].
#   python mktrain.py join            текст к строкам: два чтения v1 совпали — берём; нет — решает обычная OCR (lines_ds/labels.json)
#   python mktrain.py make <зерно> <настоящих кусков> <нарисованных> <страниц> <таблиц риска>
#   python mktrain.py val             24 отложенные картинки целиком
import sys,json,random,io,re,collections,difflib,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
R=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R/'scripts'),str(R/'scripts/pipeline'),str(R/'scripts/eval'),str(R/'scripts/reading'),str(Path(__file__).resolve().parent)]
import text_repair as tr
O=R/'work/reading/lines_ds'; OUT=R/'work/reading/spot_train'; OUT.mkdir(exist_ok=True); one=lambda t:' '.join(t.split()); key=lambda t,f,b:t+Path(f).name+str([round(v) for v in b])
def rows_line(im,q): return im.crop((max(0,q[0]-2),max(0,q[1]-2),min(im.width,q[2]+3),min(im.height,q[3]+3)))
def judge(a):                                      # обычная OCR по строкам: старая и новая
    import cyrpad_fn as c; f,js=a; im=Image.open(f).convert('RGB'); return [(k,c.read(rows_line(im,q))) for k,q in js]
def join():
    from concurrent.futures import ProcessPoolExecutor
    D=[d for d in json.loads((O/'index2.json').read_text(encoding='utf-8')) if not d['test']]; T=json.loads((O/'text.json').read_text(encoding='utf-8')); NEW={(str(R/b['file']),tuple(round(v,1) for v in b['box'])):b for b in json.load(open(R/'work/reading/books_new/blocks.json',encoding='utf-8'))}; b_=tr.bare; c=collections.Counter(); ask=collections.defaultdict(list); L=[]
    for d in D:
        h=np.median([q[3]-q[1] for b in d['blocks'] for q in b['rows']] or [1]); P={'file':d['file'],'src':d['src'],'val':d['val'],'size':d['size'],'blocks':[],'bad':[q for q in d['extra'] if q[2]-q[0]>1.5*(q[3]-q[1]) and d['src']=='new']}; L.append(P)
        for b in d['blocks']:
            big=len(b['rows'])==1 and b['det']!=1 and not b['rot'] and b['rows'][0][3]-b['rows'][0][1]>2.2*h
            if not b['ok'] or big or b['rot']: P['bad'].append(b['block']); c['блок сомнительный']+=1; continue
            t=NEW[(d['file'],tuple(b['block']))]['paddle'] if d['src']=='new' else T.get(key('b',d['file'],b['block']),''); tb=[one(x) for x in t.split('\n') if x.strip()]; B=[]; n=len(b['rows'])
            for i,q in enumerate(b['rows']):
                x=tb[i] if len(tb)==n else None; y=one(T.get(key('l',d['file'],q),'')) if (n>1 or d['src']!='new') else x
                if x and (b_(x)==b_(y) or (x and not b_(x) and x==y)): c['два чтения совпали']+=1; B.append([x,q,1])
                else: B.append([x or y,q,0]); B[-1]+=[x,y]; ask[d['file']].append((len(L)-1,len(P['blocks']),i,q))
            P['blocks'].append(B)
    print(dict(c),'спорных строк',sum(map(len,ask.values())),flush=True); t=time.time(); J=[(f,[((a,b,i),q) for a,b,i,q in v]) for f,v in ask.items()]
    with ProcessPoolExecutor(3) as ex:
        for res in ex.map(judge,J,chunksize=4):
            for (a,b,i),(e,z) in res:
                r=L[a]['blocks'][b][i]; x,y=r[3],r[4]; r3=[v for v in (x,y) if v and b_(v) in (b_(e),b_(z)) and b_(v)]
                if r3: r[0],r[2]=r3[0],1; c['решила обычная OCR']+=1
                elif x and y and len(b_(x))>8 and difflib.SequenceMatcher(None,b_(x),b_(y)).ratio()>.93: r[0],r[2]=x,1; c['почти совпали, взято из блока']+=1
                elif b_(e) and b_(e)==b_(z): r[0],r[2]=e,1; c['обе обычные согласны']+=1
                else: c['не взято']+=1
                del r[3:]
    (O/'labels.json').write_text(json.dumps(L,ensure_ascii=False),encoding='utf-8'); print(dict(c),round(time.time()-t),'с'); print('строк с текстом',sum(r[2] for p in L for b in p['blocks'] for r in b),'из',sum(1 for p in L for b in p['blocks'] for r in b))
LIM=160                                             # было 70: большие матрицы целиком (99-147 строк) в обучение не попадали
def window(r,p,whole):                              # окно, не режущее ни одной строки: расширяем, пока задеты; сомнительного внутри быть не должно
    W,H=p['size']; Q=[(q,ok) for b in p['blocks'] for _,q,ok in b]+[(q,0) for q in p['bad']]
    if whole: w=[0,0,W,H]
    else:
        a,b=r.uniform(.2,.8)*W,r.uniform(.18,.8)*H; x,y=r.uniform(0,W-a),r.uniform(0,H-b); w=[x,y,x+a,y+b]
        for _ in range(40):
            z=[q for q,_ in Q if q[0]<w[2] and q[2]>w[0] and q[1]<w[3] and q[3]>w[1] and not(q[0]>=w[0]+1 and q[2]<=w[2]-1 and q[1]>=w[1]+1 and q[3]<=w[3]-1)]
            if not z: break
            w=[min([w[0]]+[q[0]-3 for q in z]),min([w[1]]+[q[1]-3 for q in z]),max([w[2]]+[q[2]+3 for q in z]),max([w[3]]+[q[3]+3 for q in z])]
        w=[max(0,int(w[0])),max(0,int(w[1])),min(W,int(w[2])),min(H,int(w[3]))]
    ins=[(q,ok) for q,ok in Q if q[0]<w[2] and q[2]>w[0] and q[1]<w[3] and q[3]>w[1]]
    return w if ins and all(ok for _,ok in ins) and 1<=len(ins)<=LIM else None
def cut(p,w): return [B for B in ([[t,[q[0]-w[0],q[1]-w[1],q[2]-w[0],q[3]-w[1]]] for t,q,_ in b if w[0]<=(q[0]+q[2])/2<=w[2] and w[1]<=(q[1]+q[3])/2<=w[3]] for b in p['blocks']) if B]
it2=lambda q,b:max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1]))
def matrix(r,FN):                                   # таблица риска: цветные клетки или кружки 4x4 с числами, подписи сбоку и снизу
    f=ImageFont.truetype(r.choice(FN),r.randint(13,24)); s=r.randint(30,46); nx,ny=r.randint(1,4),r.randint(1,4); gx,gy=r.randint(12,60),r.randint(8,30); fw=round(f.getlength('120-139')); x0,y0=fw+r.randint(26,70),r.randint(40,90); W,H=x0+nx*(4*s+gx)+fw+40,y0+ny*(4*s+gy)+60; im=Image.new('RGB',(W,H),r.choice(['white','white',(225,232,245)])); d=ImageDraw.Draw(im); G=[]; C=[[(170,30,40),(250,150,50),(90,190,140)],[(150,0,10),(235,30,40),(255,240,0),(120,190,70)],[(90,140,210),(140,180,225),(190,210,240)]]; C=r.choice(C); circ=r.random()<.6; fr=r.random()<.35
    def put(t,cx,cy,col): b=d.textbbox((0,0),t,font=f); x,y=cx-(b[0]+b[2])/2,cy-(b[1]+b[3])/2; d.text((x,y),t,font=f,fill=col); return list(d.textbbox((x,y),t,font=f))
    u=lambda A:[min(a[0] for a in A),min(a[1] for a in A),max(a[2] for a in A),max(a[3] for a in A)]
    if r.random()<.7:
        for i in range(nx): t=r.choice(['Женщины','Мужчины','Не курит','Курит','Некурящие','Курящие','Возраст','САД']); G.append([[t,put(t,x0+i*(4*s+gx)+2*s,y0-22,'black')]])
    for j in range(ny):
        base=r.randint(1,55)
        for i in range(nx):
            B=[]
            for a in range(4):
                N=[max(0,base+(3-a)*r.randint(1,4)+k*r.randint(1,3)) for k in range(4)]; tx=[f'{n/10:.1f}' if fr else str(n) for n in N]; A=[]
                for k in range(4):
                    x,y=x0+i*(4*s+gx)+k*s,y0+j*(4*s+gy)+a*s; col=C[min(len(C)-1,(a*2+3-k)//3)]; (d.ellipse if circ else d.rectangle)([x+1,y+1,x+s-2,y+s-2] if circ else [x,y,x+s,y+s],fill=col); A.append(put(tx[k],x+s/2,y+s/2,'white' if sum(col)<420 else 'black'))
                B.append([' '.join(tx),u(A)])
            G.append(B)
        for a in range(4): t=str(r.choice([100,120,140,160,180])+0) if r.random()<.6 else f'{(z:=r.randint(10,17)*10)}-{z+19}'; G.append([[t,put(t,x0-12-f.getlength(t)/2,y0+j*(4*s+gy)+a*s+s/2,'black')]])
        if r.random()<.7: t=r.choice([str(r.randint(8,17)*5),f'{(z:=r.randint(8,17)*5)}-{z+4}']); G.append([[t,put(t,W-fw/2-24,y0+j*(4*s+gy)+2*s,'black')]])
    F=[q for b in G for _,q in b]; return (im,G) if all(q[0]>=0 and q[1]>=0 and q[2]<=W and q[3]<=H for q in F) and not any(it2(a,b) for i,a in enumerate(F) for b in F[:i]) else None
def make(seed,nr,nd,np_,nm):
    import pymupdf, mklines as ml; r=random.Random(seed); L=[p for p in json.loads((O/'labels.json').read_text(encoding='utf-8')) if not p['val'] and any(b for b in p['blocks'])] if nr else []; wt=[min(150,sum(len(b) for b in p['blocks']))**.6*(.35 if p['src']=='synth' else 1) for p in L]; ims={}
    import eval_five_steps as E; ml.SKIP.update((b,int(re.match(r'p(\d+)',Path(q).name)[1])+z) for b,_,q in E.pictures()[::3] for z in (-1,0,1)); gold={tr.bare(g['text']) for X in E.GOLD.values() for g in X}
    T=[t for t in (json.loads(l)['text'] for l in open(R/'work/reading/train/train.jsonl',encoding='utf-8')) if 1<len(t)<230 and not(len(tr.bare(t))>12 and tr.bare(t) in gold)]; docs=[pymupdf.open(p) for p in sorted((R.parent/'pipeline/data').glob('*.pdf'))]; D=[]; c=collections.Counter()
    for k,n in (('real',nr),('drawn',nd),('page',np_),('matrix',nm)):
        m=tries=0
        while m<n and tries<n*60:
            tries+=1
            if k=='real':
                p=r.choices(L,wt)[0]; w=window(r,p,r.random()<.22)
                if not w: continue
                if p['file'] not in ims:
                    if len(ims)>150: ims.clear()
                    ims[p['file']]=Image.open(p['file']).convert('RGB')
                im,G=ims[p['file']].crop(w),cut(p,w)
            elif k=='matrix':
                s=matrix(r,ml.FN)
                if not s: continue
                im,G=s
            else:
                s=ml.drawn(r,T,groups=True) if k=='drawn' else ml.page(r,docs,groups=True)
                if not s: continue
                im,G=s
            G=[[[one(t),q] for t,q in b if t.strip()] for b in G]; G=[b for b in G if b]
            if not G or max(im.size)>3200: continue
            z=r.uniform(.55,.95) if r.random()<.4 and min(q[3]-q[1] for b in G for _,q in b)>14 else 1
            if z<1: im=im.resize((max(8,round(im.width*z)),max(8,round(im.height*z))),r.choice([Image.BICUBIC,Image.BILINEAR,Image.LANCZOS])); G=[[[t,[v*z for v in q]] for t,q in b] for b in G]
            if r.random()<.3: q=io.BytesIO(); im.save(q,'JPEG',quality=r.randint(25,80)); im=Image.open(io.BytesIO(q.getvalue())).convert('RGB')
            nm_=f'{seed}_{k}_{m:05}.png'; im.save(OUT/nm_); D.append({'file':nm_,'kind':k,'size':im.size,'blocks':[[[t,[round(v,1) for v in q]] for t,q in b] for b in G]}); m+=1; c[k]+=1; c['строк']+=sum(map(len,G))
    (OUT/f'{seed}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(seed,dict(c))
def val():
    D=[]
    for p in json.loads((O/'labels.json').read_text(encoding='utf-8')):
        if not p['val'] or p['src']=='synth': continue
        r=random.Random(p['file']); W,H=p['size']
        for i in range(8):
            w=window(r,p,i==0)
            if w: im=Image.open(p['file']).convert('RGB').crop(w); n=f"val_{len(D):03}.png"; im.save(OUT/n); D.append({'file':n,'kind':'val','size':im.size,'blocks':cut(p,w),'from':Path(p['file']).name}); break
    (OUT/'val.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print('контрольных',len(D),'строк',sum(len(b) for x in D for b in x['blocks']))
if __name__=='__main__': {'join':join,'val':val}.get(sys.argv[1],lambda:make(*map(int,sys.argv[2:7])))()
