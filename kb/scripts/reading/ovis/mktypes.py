# недостающие типы для «найти и прочитать строки»: круговые схемы, SCORE2 с наклонной шапкой, вертикальные подписи, графики, таблицы показателей, знаки ↑ ↓ β ² ▪, сильное размытие.
#   python mktypes.py <зерно> <сколько> [лист.png]      слова случайные из книг; проверочные рисунки и их тексты не используются
import sys,json,random,io,math,collections
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import mktrain as mk, mklines as ml
from fontTools.ttLib import TTFont
CM={f:set(TTFont(f,fontNumber=0).getBestCmap()) for f in ml.FN}; ml.FN=[f for f in ml.FN if all(ord(c) in CM[f] for c in '↑↓βα²³¹⁴▪•–≥≤Δ—')]; HAVE=set.intersection(*(CM[f] for f in ml.FN))   # без нужных знаков шрифт рисует пустой квадрат
OUT=mk.OUT; ft=lambda f,n:ImageFont.truetype(f,n); COL=[(235,60,40),(40,170,80),(20,165,235),(255,240,20),(240,140,30),(120,90,170),(200,215,240),(250,225,225)]; ink=lambda c:'white' if sum(c)<430 else 'black'; u=lambda A:[min(a[0] for a in A),min(a[1] for a in A),max(a[2] for a in A),max(a[3] for a in A)]
hit=lambda a,b,p=2:a[0]-p<b[2] and b[0]-p<a[2] and a[1]-p<b[3] and b[1]-p<a[3]
def put(d,cx,cy,t,f,c): b=d.textbbox((0,0),t,font=f); x,y=cx-(b[0]+b[2])/2,cy-(b[1]+b[3])/2; d.text((x,y),t,font=f,fill=c); return list(d.textbbox((x,y),t,font=f))
def left(d,x,y,t,f,c): d.text((x,y),t,font=f,fill=c); return list(d.textbbox((x,y),t,font=f))
def turned(im,cx,cy,t,f,c,a):                       # строка под углом; рамка по осям вокруг самих букв
    b=f.getbbox(t); w,h=b[2]-b[0]+4,b[3]-b[1]+4; m=Image.new('L',(w,h),0); ImageDraw.Draw(m).text((2-b[0],2-b[1]),t,font=f,fill=255); m=m.rotate(a,expand=True,resample=Image.BICUBIC); q=m.point(lambda v:255*(v>60)).getbbox(); x,y=round(cx-m.width/2),round(cy-m.height/2); im.paste(Image.new('RGB',m.size,c),(x,y),m); return [x+q[0],y+q[1],x+q[2],y+q[3]]
def dec(r,t):                                       # знаки, на которых модель ошибается
    k=r.random(); t=t.strip()
    if k<.22: return r.choice('↑↓')+' '+t
    if k<.32: return t+' '+r.choice('↑↓')
    if k<.40: return r.choice(['β-АБ','β-адреноблокаторы','α-АБ','β1-АБ'])+(', '+t if r.random()<.5 else '')
    if k<.50: return t+r.choice(['¹','²','³','¹,²','²,³','*','**','***'])
    if k<.62: return r.choice(['▪','▪','•','–'])+' '+t
    if k<.70: return r.choice(['≥','≤','<','>'])+str(r.randint(2,180))+r.choice(['%',' мм рт. ст.',' ммоль/л',' мин',' мл/мин'])
    return t
def words(r,T,n=1): L=ml.one(r.choice(T)).split(); i=r.randrange(max(1,len(L)-n+1)); return ' '.join(L[i:i+n]).strip('.,;:()[]«»#*')
def long(r,T,a=7,b=15):
    for _ in range(60):
        w=words(r,T)
        if a<=len(w)<=b and w.isalpha(): return w
    return 'гипертензия'
def circle(r,T):                                    # круговая схема: кружки, в них слово, разбитое на куски; в середине подписи со стрелками
    W,H=r.randint(900,1450),r.randint(560,900); im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); G=[]; F=r.choice(ml.FN); n=r.randint(9,18); rad=r.randint(34,46); a,b=W/2-rad-r.randint(12,60),H/2-rad-r.randint(12,50); fs=r.randint(13,18); busy=[]
    if r.random()<.6: d.ellipse([W/2-a-rad,H/2-b-rad,W/2+a+rad,H/2+b+rad],outline=r.choice(COL[:5]),width=r.randint(3,8)); a-=14; b-=14
    for i in range(n):
        t=2*math.pi*(i+r.uniform(-.12,.12))/n; cx,cy=W/2+(a-10)*math.cos(t),H/2+(b-10)*math.sin(t); q=[cx-rad*1.15,cy-rad,cx+rad*1.15,cy+rad]
        if any(hit(q,z) for z in busy): continue
        busy.append(q); c=r.choice(COL); d.ellipse(q,fill=c,outline=r.choice([None,'black'])); f=ft(F,fs); k=r.random()
        if k<.25: L=[r.choice(['РААС','СНС','АДГ','НУП','NO','ХБП','ИМТ','СКФ','ТЭЛА','ЛЖ','ОКС'])]
        else:
            w=long(r,T); m=r.randint(4,6); L=[w[j:j+m] for j in range(0,len(w),m)][:4]
            if len(L)>1 and len(L[-1])==1: L[-2:]=[L[-2]+L[-1]]
        h=fs+3; G.append([[s,put(d,cx,cy+(j-(len(L)-1)/2)*h,s,f,ink(c))] for j,s in enumerate(L)])
        x1,y1=W/2+(cx-W/2)*.72,H/2+(cy-H/2)*.68; d.line([(W/2+(cx-W/2)*.8,H/2+(cy-H/2)*.77),(x1,y1)],fill='black',width=2)
    for _ in range(r.randint(4,10)):
        f=ft(F,r.randint(14,21)); t=dec(r,words(r,T,r.randint(1,3)))[:38]; w=f.getlength(t); cx,cy=W/2+r.uniform(-.42,.42)*a,H/2+r.uniform(-.5,.5)*b; q=[cx-w/2-6,cy-16,cx+w/2+6,cy+16]
        if any(hit(q,z,4) for z in busy): continue
        busy.append(q); G.append([[t,put(d,cx,cy,t,f,r.choice(['black','black',(200,0,0),(0,50,110)]))]])
    for _ in range(r.randint(0,3)):
        t=words(r,T,2)[:22]; f=ft(F,r.randint(18,26)); g=r.choice([-1,1])*r.randint(20,60); w=f.getlength(t); cx,cy=r.uniform(.15,.85)*W,r.uniform(.15,.85)*H; e=w/2*math.cos(math.radians(g))+14; v=w/2*abs(math.sin(math.radians(g)))+16; q=[cx-e,cy-v,cx+e,cy+v]
        if q[0]<2 or q[1]<2 or q[2]>W-2 or q[3]>H-2 or any(hit(q,z) for z in busy): continue
        busy.append(q); G.append([[t,turned(im,cx,cy,t,f,r.choice([(150,0,0),(0,90,40),(0,0,0)]),g)]])
    return im,G
def score(r,T,big=False):                                     # таблица риска: наклонная шапка, под ней ряд чисел, по бокам давление и возраст
    F=r.choice(ml.FN); f=ft(F,r.randint(13,21)); fh=ft(F,r.randint(12,17)); s=r.randint(30,44); nx,ny=(4,r.choice([3,4,4])) if big else (r.randint(1,4),r.randint(1,4)); gx,gy=r.randint(14,50),r.choice([0,0,r.randint(8,26)]); top=r.randint(120,170); x0=round(f.getlength('160-179'))+r.randint(30,150); W,H=x0+nx*(4*s+gx)+100,top+ny*(4*s+gy)+r.randint(20,70); im=Image.new('RGB',(W,H),r.choice(['white','white',(240,238,248)])); d=ImageDraw.Draw(im); G=[]; C=r.choice([[(170,30,40),(250,150,50),(90,190,140)],[(140,45,45)]*3,[(150,0,10),(235,30,40),(255,240,0),(120,190,70)]]); circ=r.random()<.65; ang=r.choice([45,45,50,40,60,90]); st=r.choice([(3.0,1),(4,1),(3.0,1)]); dot=r.choice(['.','.',',']); dash=r.choice(['-','-','–'])
    lab=[(f'{st[0]+k:.1f}{dash}{st[0]+k+.9:.1f}' if isinstance(st[0],float) else f'{st[0]+k}').replace('.',dot) for k in range(4)]; sec=r.random()<.65; base=top-(24 if sec else 6)
    for i in range(nx):
        x=x0+i*(4*s+gx); G.append([[t,turned(im,x+k*s+s/2+4,base-26,t,fh,(30,30,30),ang)] for k,t in enumerate(lab)])
        if sec: fz=ft(F,max(11,fh.size-1)); y=top-14; q=[put(d,x+(k+1)*s,y,t,fz,'black') for k,t in enumerate(['150','200','250'])]; G.append([['150 200 250',u(q)]])
        t=r.choice(['Не курит','Курит','Женщины','Мужчины','Некурящие','Курящие']); G.append([[t,put(d,x+2*s,16 if ang!=90 else 12,t,f,'black')]])
        for j in range(ny):
            b0=r.randint(1,58); B=[]
            for a in range(4):
                N=[max(0,b0+(3-a)*2+k*r.randint(1,3)) for k in range(4)]; A=[]; y=top+j*(4*s+gy)+a*s
                for k,v in enumerate(N): c=C[min(len(C)-1,(a*2+3-k)//3)]; (d.ellipse if circ else d.rectangle)([x+k*s+1,y+1,x+k*s+s-2,y+s-2],fill=c); A.append(put(d,x+k*s+s/2,y+s/2,str(v),f,ink(c)))
                B.append([' '.join(map(str,N)),u(A)])
            G.append(B)
    for j in range(ny):
        for a,t in enumerate(['160-179','140-159','120-139','100-119']): y=top+j*(4*s+gy)+a*s+s/2; G.append([[t,put(d,x0-14-f.getlength(t)/2,y,t,f,'black')]])
        z=r.randint(8,17)*5; t=f'{z}-{z+4}'; G.append([[t,put(d,W-48,top+j*(4*s+gy)+2*s,t,f,'black')]])
    return im,G
def chart(r,T):                                     # график: оси с числами, кривые, вертикальное название оси, подписи
    W,H=r.randint(640,1200),r.randint(420,760); im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); F=r.choice(ml.FN); f=ft(F,r.randint(13,20)); x0,y0,x1,y1=r.randint(80,120),r.randint(40,70),W-r.randint(20,60),H-r.randint(70,100); G=[]; d.line([(x0,y0),(x0,y1),(x1,y1)],fill='black',width=2); nx,ny=r.randint(4,8),r.randint(3,7); sx,a0=r.choice([(10,30),(5,40),(1,0),(20,0)]); sy=r.choice([1,2,5,10,20,.5])
    for k in range(nx): x=x0+(x1-x0)*(k+.5)/nx; t=str(a0+sx*k); G.append([[t,put(d,x,y1+16,t,f,'black')]]); d.line([(x,y1),(x,y1+5)],fill='black')
    for k in range(ny): y=y1-(y1-y0)*(k+.3)/ny; t=f'{sy*k:g}'.replace('.',r.choice(',.'))+('%' if sy>5 and r.random()<.3 else ''); G.append([[t,put(d,x0-10-f.getlength(t)/2,y,t,f,'black')]]); r.random()<.5 and d.line([(x0,y),(x1,y)],fill=(205,205,205))
    for c in r.sample(COL[:6],r.randint(1,4)):
        p=[(x0+(x1-x0)*i/20,y1-(y1-y0)*min(.98,(.05+r.uniform(0,.03)+(i/20)**r.uniform(.8,2.4)*.8))) for i in range(21)]; d.line(p,fill=c,width=r.randint(2,4))
    t=words(r,T,r.randint(2,4))[:34]; G.append([[t,put(d,(x0+x1)/2,y1+46,t,f,'black')]]); t=(words(r,T,r.randint(2,3))+r.choice(['',', %',', мм рт. ст.']))[:30]
    if f.getlength(t)<y1-y0+20: G.append([[t,turned(im,20,(y0+y1)/2,t,f,(0,0,0),90)]])
    t=words(r,T,r.randint(3,5))[:60]
    if f.getlength(t)<W-40: G.append([[t,put(d,W/2,18,t,f,'black')]])
    return im,G
def upright(r,T):                                   # схема с вертикальными надписями между пунктирами или вдоль стрелок
    s=ml.drawn(r,T,groups=True)
    if not s: return None
    im,G=s; n=r.randint(1,4); w=r.randint(44,70); side=r.random()<.5; o=Image.new('RGB',(im.width+n*w+10,im.height),'white'); dx=n*w+10 if side else 0; o.paste(im,(dx,0)); G=[[[t,[q[0]+dx,q[1],q[2]+dx,q[3]]] for t,q in b] for b in G]; d=ImageDraw.Draw(o); F=r.choice(ml.FN)
    for i in range(n):
        x=(i*w+w/2+3) if side else im.width+i*w+w/2+5; t=dec(r,words(r,T,r.randint(1,3)))[:32]; f=ft(F,r.randint(15,24)); l=f.getlength(t)
        if l>im.height-24: continue
        y=r.uniform(l/2+8,im.height-l/2-8); G.append([[t,turned(o,x,y,t,f,r.choice([(0,0,0),(0,0,0),(160,0,0)]),r.choice([90,90,90,-90]))]])
        if r.random()<.7:
            for yy in range(4,im.height-8,14): d.line([(x+w/2-3,yy),(x+w/2-3,yy+7)],fill=(60,60,60),width=1)
    return o,G
def lab(r,T):                                       # таблица показателей: много коротких чисел со знаками
    F=r.choice(ml.FN); f=ft(F,r.randint(14,20)); nc,nr=r.randint(3,6),r.randint(4,12); w0=r.randint(190,300); w=r.randint(85,140); h=f.size+r.randint(10,18); W,H=w0+nc*w+24,(nr+1)*h+50; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); G=[]; t=words(r,T,4)[:48]; G.append([[t,put(d,W/2,18,t,f,'black')]]) if f.getlength(t)<W-20 else None; y0=38; head=r.choice([(255,255,255),(210,225,240),(235,235,235)]); d.rectangle([10,y0,W-14,y0+h],fill=head)
    cell=lambda:r.choice([f'<{r.randint(2,60)}',f'≥{r.randint(2,900)}',f'>{r.randint(2,99)}',f'≤{r.randint(2,99)}',str(r.randint(1,400)),f'{r.uniform(.1,9):.1f}'.replace('.',r.choice(',.')),f'{r.randint(1,40)}-{r.randint(41,99)}','-','+','Нет данных' if w>105 else '—'])
    for j in range(nr+1):
        y=y0+j*h
        if j: t=(r.choice(['hs-cTnT','hs-cTnI','NT-proBNP','BNP','СКФ','ЛПНП','НbА1с'])+' ' if r.random()<.45 else '')+words(r,T,2)[:18]; G.append([[t,left(d,16,y+4,t,f,'black')]]) if f.getlength(t)<w0-14 else None
        for k in range(nc):
            t=r.choice(['Очень низкий','Низкий','Высокий','0 ч','1 ч','2 ч','Норма','Δ 1 ч','Класс','Доза']) if not j else cell()
            if f.getlength(t)<w-10: G.append([[t,put(d,w0+k*w+w/2+10,y+h/2,t,f,'black')]])
        if r.random()<.9: d.line([(10,y),(W-14,y)],fill=(120,120,120))
    [d.line([(w0+k*w+10,y0),(w0+k*w+10,y0+(nr+1)*h)],fill=(120,120,120)) for k in range(nc+1)] if r.random()<.7 else None; return im,G
def signs(r,T):                                     # обычная схема, но со стрелками, греческими буквами, индексами и маркерами
    return ml.drawn(r,[dec(r,words(r,T,r.randint(1,6))) for _ in range(60)],groups=True)
KIND={'circle':(circle,.24),'score':(score,.22),'upright':(upright,.2),'signs':(signs,.16),'lab':(lab,.1),'chart':(chart,.08),'grid':(lambda r,T:score(r,T,True),0)}     # grid – большая таблица риска целиком, 48-64 ряда чисел; только по запросу
def blur(r,im,G):                                   # как в книгах: рисунок был мелким и его растянули
    m=sorted(q[3]-q[1] for b in G for _,q in b); h=m[len(m)//4]; k=r.random()
    if k<.5: z=max(.42,min(1,r.uniform(7.5,11)/h)); a=im.resize((round(im.width*z),round(im.height*z)),Image.BILINEAR); r.random()<.6 and (q:=io.BytesIO()) and (a.save(q,'JPEG',quality=r.randint(40,85)),(a:=Image.open(io.BytesIO(q.getvalue())).convert('RGB'))); return a.resize(im.size,Image.BICUBIC)
    if k<.75: q=io.BytesIO(); im.save(q,'JPEG',quality=r.randint(25,80)); return Image.open(io.BytesIO(q.getvalue())).convert('RGB')
    return im
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); r=random.Random(seed); import eval_five_steps as E, text_repair as tr
    gold={tr.bare(g['text']) for X in E.GOLD.values() for g in X}; T=[t for t in (json.loads(l)['text'] for l in open(mk.R/'work/reading/train/train.jsonl',encoding='utf-8')) if 1<len(t)<230 and not(len(tr.bare(t))>12 and tr.bare(t) in gold)]; D=[]; c=collections.Counter(); show=[]
    while len(D)<n:
        k=sys.argv[5] if len(sys.argv)>5 else r.choices(list(KIND),[v[1] for v in KIND.values()])[0]; s=KIND[k][0](r,T)
        if not s: continue
        im,G=s; G=[[[ml.one(t),q] for t,q in b if t.strip()] for b in G]; G=[b for b in G if b]; A=[q for b in G for _,q in b]
        if any(ord(ch) not in HAVE for b in G for t,_ in b for ch in t): c['нет знака в шрифте']+=1; continue
        if len(A)<3 or len(A)>(150 if k=='grid' else 75) or any(q[0]<0 or q[1]<0 or q[2]>im.width or q[3]>im.height for q in A) or (k not in('score','grid') and any(mk.it2(a,b)>.15*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])) for i,a in enumerate(A) for b in A[:i])): c['отброшено '+k]+=1; continue
        im=blur(r,im,G); nm=f'{seed}_{k}_{len(D):05}.png'; im.save(OUT/nm); D.append({'file':nm,'kind':k,'size':im.size,'blocks':[[[t,[round(float(v),1) for v in q]] for t,q in b] for b in G]}); c[k]+=1; c['строк']+=len(A)
    (OUT/f'{seed}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(seed,dict(c))
    if len(sys.argv)>3:
        S=Image.new('RGB',(2100,2100),'gray'); P={}
        for x in D: P.setdefault(x['kind'],[]).append(x)
        L=[x for k in KIND for x in P.get(k,[])[:2]][:9] if len(sys.argv)<5 else P.get(sys.argv[4],[])[:9]
        for i,x in enumerate(L):
            im=Image.open(OUT/x['file']); d=ImageDraw.Draw(im); [d.rectangle(q,outline=(255,0,255)) for b in x['blocks'] for _,q in b]; im.thumbnail((695,695)); S.paste(im,(i%3*700,i//3*700)); print(x['file'],[' / '.join(t for t,_ in b) for b in x['blocks']][:14])
        S.save(sys.argv[3])
