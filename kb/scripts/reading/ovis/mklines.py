# примеры «найти строки и прочитать» (родной вид PaddleOCR-VL): картинка -> «текст<|LOC|>x8» на каждую строку. python mklines.py <сколько> <зерно>
import sys,json,random,io,math,collections
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageFilter
R=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R/'scripts'),str(R/'scripts/pipeline'),str(R/'scripts/eval'),str(R/'scripts/reading')]
import pymupdf, make_train as mt, eval_five_steps as E, text_repair as tr
FN=[str(p) for f in mt.FONTS for p in [Path('C:/Windows/Fonts')/Path(f).name] if p.exists()]
OUT=R/'work/reading/lines_train'; OUT.mkdir(exist_ok=True); one=lambda t:' '.join(t.split())
def answer(L,w,h):                             # L: [(текст,[x0,y0,x1,y1])]; порядок: рядами сверху вниз, в ряду слева направо
    L=sorted(L,key=lambda b:b[1][1]); rows=[]
    for b in L:
        if rows and b[1][1]<rows[-1][0][1][1]+0.5*(rows[-1][0][1][3]-rows[-1][0][1][1]): rows[-1].append(b)
        else: rows.append([b])
    q=lambda v,s:max(0,min(1000,round(v/s*1000))); o=[]
    for t,(a,b,c,d) in (x for r in rows for x in sorted(r,key=lambda x:x[1][0])):
        a,b,c,d=q(a,w),q(b,h),q(c,w),q(d,h); o.append(one(t)+''.join(f'<|LOC_{v}|>' for v in (a,b,c,b,c,d,a,d)))
    return '\n'.join(o)
def real_pool():
    N=json.load(open(R/'work/reading/books_new/blocks.json',encoding='utf-8')); A=json.load(open(R/'work/reading/books/blocks.json',encoding='utf-8')); P=collections.defaultdict(list); big=lambda t:len(tr.bare(t or ''))>14
    ours={tr.bare(b['paddle']) for b in A if big(b['paddle'])}
    for b in N: P[b['file']].append(b)
    out={f:L for f,L in P.items() if not any(tr.bare(b['paddle'] or '') in ours for b in L if big(b['paddle']))}; print('настоящих рисунков',len(out),'из',len(P),'(остальные похожи на наши 10 книг)'); return out
def split(P):
    LN={k.replace(chr(92),'/'):v for k,v in json.load(open(R/'work/reading/frames/lines.json',encoding='utf-8')).items()}; ar=lambda a:max(1,(a[2]-a[0])*(a[3]-a[1])); it=lambda a,b:max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    for f,L in P.items():
        A=LN[f.replace(chr(92),'/')]
        for b in L:
            rows=[]
            for q in sorted((q for q in A if it(q,b['box'])>.5*ar(q)),key=lambda q:q[1]+q[3]):
                y=(q[1]+q[3])/2
                if rows and rows[-1][1]<y<rows[-1][3]: r=rows[-1]; rows[-1]=[min(r[0],q[0]),min(r[1],q[1]),max(r[2],q[2]),max(r[3],q[3])]
                else: rows.append(list(q))
            t=[x for x in (b['paddle'] or '').split('\n') if x.strip()]; b['lines']=list(zip(t,rows)) if len(t)==len(rows) else None
        P[f]+=[{'box':q,'paddle':'','mark':'','lines':None,'extra':1} for q in A if not any(it(q,b['box'])>.3*ar(q) for b in L if 'extra' not in b)]
    return P
def bad(b): return not b['lines'] or (b['mark']!='хорошо' and (b['sure'] or 0)<.9)
def real(r,P,ims):
    f=r.choice(list(P)); L=P[f]; im=ims[f]; W,H=im.size
    for _ in range(30):
        if r.random()<.3 and len(L)<=26: x0,y0,x1,y1=0,0,W,H
        else: w,h=r.uniform(.35,.95)*W,r.uniform(.35,.95)*H; x0,y0=r.uniform(0,W-w),r.uniform(0,H-h); x1,y1=x0+w,y0+h
        ins=[b for b in L if b['box'][0]>=x0 and b['box'][1]>=y0 and b['box'][2]<=x1 and b['box'][3]<=y1]; cut=[b for b in L if b not in ins and min(b['box'][2],x1)>max(b['box'][0],x0)+2 and min(b['box'][3],y1)>max(b['box'][1],y0)+2]
        if len(ins)>=2 and not cut and len(ins)<=26 and sum(map(bad,ins))<=.1*len(ins): break
    else: return None
    x0,y0=int(x0),int(y0); c=im.crop((x0,y0,int(x1),int(y1))); G=[(t,[q[0]-x0,q[1]-y0,q[2]-x0,q[3]-y0]) for b in ins if b['lines'] for t,q in b['lines']]; return (c,G) if G else None
def rowsof(d,x,y,t,f,al):
    ls=t.split('\n'); w=[d.textlength(l,font=f) for l in ls]; m=max(w); h=d.textbbox((0,0),'A',font=f)[3]+4; o=[]
    for i,l in enumerate(ls): dx=(m-w[i])/2 if al=='center' else 0; o.append((l,list(d.textbbox((x+dx,y+i*h),l,font=f))))
    return o
def drawn(r,T,groups=False):
    W,H=r.randint(900,1500),r.randint(550,1150); bg=r.choice(['white']*4+[(240,246,252),(250,250,245)]); im=Image.new('RGB',(W,H),bg); d=ImageDraw.Draw(im); G=[]; fs=r.randint(14,26); fn=r.choice(FN); y=r.randint(8,30); prev=[]; gr=[]
    if r.random()<.5:
        f=ImageFont.truetype(fn,int(fs*1.25)); t=one(r.choice(T))[:70]; 
        if f.getlength(t)<W-60: x=r.choice([20,(W-f.getlength(t))/2]); d.text((x,y),t,font=f,fill=r.choice(['black',(0,51,102),(160,0,0)])); G.append((t,list(d.textbbox((x,y),t,font=f)))); gr.append([G[-1]]); y=G[-1][1][3]+r.randint(14,40)
    st=r.choice(['flow','flow','grid']); 
    while y<H-60 and len(G)<34:
        n=r.randint(1,4); gap=r.randint(14,60); cw=(W-gap*(n+1))/n; row=[]; bh=0
        for i in range(n):
            f=ImageFont.truetype(fn,max(12,fs+r.randint(-3,2))); t=r.choice(T); mw=min(cw-26,r.uniform(.5,1)*cw); ws=one(t).split(); ls=[]; cur=''
            for w in ws:
                if cur and f.getlength(cur+' '+w)>mw: ls.append(cur); cur=w
                else: cur=(cur+' '+w).strip()
            ls.append(cur); ls=ls[:7]; t='\n'.join(ls); al=r.choice(['center','center','left']); b=d.multiline_textbbox((0,0),t,font=f,align=al,spacing=4)
            if b[2]-b[0]>cw-8: continue
            row.append((i,t,f,al,b)); bh=max(bh,b[3]-b[1])
        if not row: break
        bh+=r.randint(12,34)
        if y+bh>H-8: break
        now=[]
        for i,t,f,al,b in row:
            x0=gap+i*(cw+gap); fill,ink=r.choice(mt.FILL); box=[x0,y,x0+cw,y+bh]; shape=r.choice(['rect','rect','round','none']) if st=='flow' else 'rect'
            if shape=='none': ink='black'
            elif shape=='rect': d.rectangle(box,fill=fill,outline=r.choice(['black',(90,90,90),(54,95,145)]),width=r.randint(1,3))
            else: d.rounded_rectangle(box,radius=min(18,bh/3),fill=fill,outline=r.choice(['black',(54,95,145)]),width=r.randint(1,3))
            tx=x0+(cw-(b[2]-b[0]))/2-b[0] if al=='center' else x0+8-b[0]; ty=y+(bh-(b[3]-b[1]))/2-b[1]; d.multiline_text((tx,ty),t,font=f,fill=ink,align=al,spacing=4); G.extend(rowsof(d,tx,ty,t,f,al)); gr.append(rowsof(d,tx,ty,t,f,al)); now.append(((box[0]+box[2])/2,y,y+bh))
        if st=='flow':
            for (cx,a,_) in now:
                if prev: px,_,pb=min(prev,key=lambda p:abs(p[0]-cx)); d.line([(px,pb),(cx,a)],fill='black',width=2); d.polygon([(cx-5,a-9),(cx+5,a-9),(cx,a)],fill='black')
        sp=r.randint(26,70) if st=='flow' else r.randint(4,16)
        if st=='flow' and now and r.random()<.35:
            t=r.choice(['Да','Нет','ДА','НЕТ','или','и']); f=ImageFont.truetype(fn,fs); cx=now[-1][0]+10; q=d.textbbox((cx,y+bh+4),t,font=f)
            if q[2]<W and q[3]<H: d.text((cx,y+bh+4),t,font=f,fill='black'); G.append((t,list(q))); gr.append([G[-1]]); sp=max(sp,q[3]-y-bh+12)
        prev=now; y+=bh+sp
    im=im.crop((0,0,W,min(H,int(max(g[1][3] for g in G))+r.randint(8,40)))) if G else im
    return (im,gr if groups else G) if len(G)>=2 else None
SKIP=set()
def page(r,docs,groups=False):
    dc=r.choice(docs); p=dc[r.randrange(12,len(dc)-8)]; W,H=p.rect.width,p.rect.height; h=r.uniform(.25,.7)*H; y=r.uniform(.06*H,.94*H-h); c=pymupdf.Rect(.05*W,y,.96*W,y+h); L=[]
    if groups and ((Path(dc.name).stem,p.number+1) in SKIP or any(pymupdf.Rect(i['bbox']).intersects(c) for i in p.get_image_info())): return None  # растровый рисунок: его текста в PDF нет; страницы проверочных рисунков не берём
    for b in p.get_text('dict')['blocks']:
        for l in b.get('lines',[]):
            t=''.join(s['text'] for s in l['spans']); q=pymupdf.Rect(l['bbox'])
            if not t.strip() or l['dir'][0]<.9: continue
            if groups and t!=t.rstrip(): q.x1-=l['spans'][-1]['size']*.25*(len(t)-len(t.rstrip()))   # хвостовые пробелы не часть строки
            if q.y0>=c.y0 and q.y1<=c.y1: L.append((t,q))
            elif q.intersects(c): return None
    if not 3<=len(L)<=40 or sum(len(t) for t,_ in L)>1500: return None
    if groups:                                             # куски одной строки (маркер, растянутые слова) склеиваем, если между ними нет линии таблицы
        dr=p.get_drawings(); V=[d['rect'] for d in dr if d['rect'].width<3 and d['rect'].height>4]+[pymupdf.Rect(x,d['rect'].y0,x,d['rect'].y1) for d in dr if d['rect'].width>=3 and d['rect'].height>4 for x in (d['rect'].x0,d['rect'].x1)]; Z=[]; HL=[pymupdf.Rect(d['rect'].x0,y,d['rect'].x1,y) for d in dr if d['rect'].width>12 for y in ((d['rect'].y0,) if d['rect'].height<3 else (d['rect'].y0,d['rect'].y1))]
        for t,q in sorted(L,key=lambda x:(round((x[1].y0+x[1].y1)/6),x[1].x0)):
            for z in Z:
                a=z[1]
                if min(a.y1,q.y1)-max(a.y0,q.y0)>.6*min(a.height,q.height) and -2<q.x0-a.x1<(45 if len(z[0].strip())<4 else 30) and not any(a.x1-2<v.x0<q.x0+2 and v.y0<(q.y0+q.y1)/2<v.y1 for v in V): z[0]+=' '+t; z[1]=a|q; break
            else: Z.append([t,pymupdf.Rect(q)])
        L=[tuple(z) for z in sorted(Z,key=lambda z:(z[1].y0,z[1].x0))]
        if any(x.intersects(y) and (x&y).height>.5*min(x.height,y.height) and (x&y).width>3 for i,(_,x) in enumerate(L) for _,y in L[:i]): return None
    if groups:                                             # строки одного абзаца или ячейки -> один блок
        M=[]
        for t,q in L:
            for b in reversed(M[-14:]):                    # ячейка таблицы: ищем строку прямо над этой, горизонтальная линия между ними разделяет
                a=b[-1][1]
                if -3<q.y0-a.y1<.75*min(q.height,20) and min(q.x1,a.x1)-max(q.x0,a.x0)>.5*min(q.width,a.width) and not any((a.y0+a.y1)/2<v.y0<(q.y0+q.y1)/2 and v.x0<(q.x0+q.x1)/2<v.x1 for v in HL): b.append((t,q)); break
            else: M.append([(t,q)])
    k=r.choice([110,130,150]); im=Image.open(io.BytesIO(p.get_pixmap(dpi=k,clip=c).tobytes('png'))).convert('RGB'); z=k/72; f=lambda t,q:(t,[(q.x0-c.x0)*z,(q.y0-c.y0)*z,(q.x1-c.x0)*z,(q.y1-c.y0)*z]); return im,([[f(t,q) for t,q in b] for b in M] if groups else [f(t,q) for t,q in L])
if __name__=='__main__':
    n,r=int(sys.argv[1]),random.Random(int(sys.argv[2])); P=split(real_pool()); ims={f:Image.open(R/f).convert('RGB') for f in P}; gold={tr.bare(g['text']) for L in E.GOLD.values() for g in L}
    T=[t for t in (json.loads(l)['text'] for l in open(R/'work/reading/train/train.jsonl',encoding='utf-8')) if 1<len(t)<230 and not(len(tr.bare(t))>12 and tr.bare(t) in gold)]; docs=[pymupdf.open(p) for p in sorted((R.parent/'pipeline/data').glob('*.pdf'))]; c=collections.Counter(); D=[]
    while len(D)<n:
        k=r.choices(['real','drawn','page'],[.52,.38,.10])[0]; s=None
        while not s: s={'real':lambda:real(r,P,ims),'drawn':lambda:drawn(r,T),'page':lambda:page(r,docs)}[k]()
        im,G=s
        if k!='page' and r.random()<.35: z=r.uniform(.6,.95); im=im.resize((round(im.width*z),round(im.height*z)),Image.BICUBIC); G=[(t,[v*z for v in b]) for t,b in G]
        if r.random()<.3: q=io.BytesIO(); im.save(q,'JPEG',quality=r.randint(30,80)); im=Image.open(io.BytesIO(q.getvalue())).convert('RGB')
        nm=f'{sys.argv[2]}_{len(D):04}.png'; im.save(OUT/nm); c[k]+=1; D.append({'file':nm,'kind':k,'n':len(G),'text':answer(G,*im.size)})
    (OUT/f'{sys.argv[2]}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(dict(c),'блоков на пример',round(sum(x['n'] for x in D)/len(D),1))
