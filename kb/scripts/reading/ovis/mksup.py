# рисунки со сносками и степенями: цифра маленькая и поднята (в подписи ¹²³), рядом похожие места с обычной цифрой (P2Y12, SCORE2, м2) – чтобы модель смотрела на картинку, а не угадывала
#   python mksup.py <зерно> <сколько> [лист.png]
import sys,json,random,io,re,collections
from PIL import Image,ImageDraw,ImageFont
import mktrain as mk, mklines as ml, mktypes as mt
SUP='⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᶠᵍ'; TO='0123456789abcdfg'; UP=dict(zip(SUP,TO)); LOW={chr(0xE000+i):str(i) for i in range(10)}; FT={}
def ft(f,n): return FT.setdefault((f,n),ImageFont.truetype(f,n))
class Pen:                                          # манера набора одного рисунка: размер и высота поднятой цифры
    def __init__(s,r,F): s.F=F; s.k=r.uniform(.56,.7); s.up=r.uniform(.30,.42); s.glyph=r.random()<.2; s.gap=r.choice([0,0,1])
    def seg(s,t):
        o=[]
        for i,c in enumerate(t):
            up=c in UP or (c==',' and 0<i<len(t)-1 and t[i-1] in UP and t[i+1] in UP); k='up' if up and not(s.glyph and c in '¹²³') else 'low' if c in LOW else 'n'; c=UP.get(c,c) if k=='up' else LOW.get(c,c)
            if o and o[-1][0]==k: o[-1][1]+=c
            else: o.append([k,c])
        return o
    def w(s,t,n): return sum(ft(s.F,n if k=='n' else max(6,round(n*s.k))).getlength(c)+(s.gap if k!='n' else 0) for k,c in s.seg(t))
    def draw(s,d,x,y,t,n,col):                      # y – верх строки обычного шрифта; возвращает рамку всех знаков
        a=ft(s.F,n).getmetrics()[0]; B=[]
        for k,c in s.seg(t):
            f=ft(s.F,n if k=='n' else max(6,round(n*s.k))); x+=s.gap if k!='n' else 0; dy=0 if k=='n' else (a-s.up*n-f.getmetrics()[0] if k=='up' else a+.14*n-f.getmetrics()[0]); d.text((x,y+dy),c,font=f,fill=col); 
            if c.strip(): B.append(d.textbbox((x,y+dy),c,font=f))
            x+=f.getlength(c)
        return mt.u(B)
def plain(t): return ''.join(LOW.get(c,c) for c in t)  # нижние индексы в подписи – обычные цифры, как и в остальных наборах
def num(r):
    return r.choice([lambda:f'{r.choice(["≥","<",">","≤","","АД ≥","САД "])}{r.randint(10,18)*10}/{r.randint(6,11)*10}',lambda:f'{r.choice(["≥","<",">","≤",""])}{r.randint(1,99)}%',lambda:f'{r.randint(1,30)}-{r.randint(31,99)}%',lambda:f'{r.choice(["<",">","≥","≤",""])}{r.randint(1,120)} {r.choice(["мин","минут","ч","часов","мес","лет","мг","дней","баллов","уд/мин","мм рт. ст."])}',lambda:f'{r.choice(["<",">","≥"])}{r.randint(1,9)},{r.randint(0,9)} ммоль/л',lambda:f'{r.randint(10,50)}-{r.randint(60,200)} мг/сут',lambda:str(r.randint(2,999)),lambda:f'{r.randint(1,12)}-{r.randint(13,24)}'])()
def unit(r):
    a=r.choice(['<30','≥30','15-29','30–59','<60','>45','≤20']); return r.choice([f'рСКФ {a} мл/мин/1,73 м²',f'СКФ {a} мл/мин/1,73м²',f'ИМТ {r.choice(["≥","<",">"])}{r.randint(18,40)} кг/м²',f'>{r.randint(80,130)} г/м²',f'≤{r.randint(1,3)},{r.randint(0,9)} см²',f'>{r.randint(20,48)} мл/м²',f'<{r.randint(10,150)}×10⁹/л',f'{r.randint(3,9)},{r.randint(0,9)} х10⁹/л',f'{r.randint(3,5)},{r.randint(1,9)}×10¹²/л',f'>{r.randint(40,55)} г/м²,⁷',f'{r.randint(1,3)},{r.randint(1,9)} л/мин/м²'])
L2,L12='\ue002','\ue001\ue002'
def flat(r):                                        # похоже на сноску, но цифра обычная или внизу
    s=r.random()<.45; return r.choice([f'P2Y{L12 if s else "12"}','SCORE2','SCORE2-OP',f'CHA{L2}DS{L2}-VASc' if s else 'CHA2DS2-VASc',f'HbA{chr(0xE001)}c' if s else 'HbA1c',f'VO{L2} макс.' if s else 'VO2 макс.',f'SpO{L2} >90%' if s else 'SpO2 >90%','иНГЛТ2','СУР3А4','PCSK9','β1-АБ','1,73м2','1,73 м2','кг/м2','V1-V6',f'I{r.randint(10,51)}.{r.randint(0,9)}','ХБП С3','класс 1','этап 2',f'H{L2}-блокаторы' if s else 'Н2-блокаторы',f'{r.randint(1,9)}0{r.randint(1,9)}',f'{r.randint(12,19)}{r.randint(1,9)}/9{r.randint(0,9)}'])
def note(r):
    k=r.random(); a=r.randint(1,9); D='⁰¹²³⁴⁵⁶⁷⁸⁹'
    return D[a if r.random()<.35 else r.randint(1,4)] if k<.72 else D[min(a,8)]+','+D[min(a,8)+1] if k<.82 else D[1]+D[r.randint(0,5)] if k<.87 else r.choice('ᵃᵇᶜᵈᶠᵍ') if k<.95 else r.choice(['*','**','***'])
def text(r,T,n):                                     # слова из книг; без букв не берём
    for _ in range(40):
        w=mt.words(r,T,n)
        if len(re.findall('[А-Яа-яA-Za-z]',w))>=3: return w
    return 'терапия'
def phrase(r,T,n=None):
    w=text(r,T,n or r.randint(1,6)); k=r.random()
    if k<.30: return w+note(r)
    if k<.50: return r.choice([num(r)+note(r),w+' '+num(r)+note(r),num(r)+note(r)+' '+w,'('+num(r)+')'+note(r)])
    if k<.63: return r.choice([unit(r),w+' '+unit(r),unit(r)+note(r) if r.random()<.3 else unit(r)])
    if k<.67: return w+r.choice(['**','*'])+note(r)
    if k<.82: return r.choice([flat(r),w+' '+flat(r),flat(r)+' '+w])
    if k<.90: return w+' '+num(r)
    return w
def foot(r,T): n=r.choice('¹²³⁴⁵⁶'); return n+r.choice([' - ',' – ',' ','',' — '])+text(r,T,r.randint(3,9))
def wrap(p,t,n,mw):
    L=[]; cur=''
    for w in t.split():
        if cur and p.w(cur+' '+w,n)>mw: L.append(cur); cur=w
        else: cur=(cur+' '+w).strip()
    return L+[cur]
def scheme(r,T):
    W,H=r.randint(820,1450),r.randint(460,1000); im=Image.new('RGB',(W,H),r.choice(['white']*4+[(242,247,252)])); d=ImageDraw.Draw(im); p=Pen(r,r.choice(ml.FN)); n=r.randint(15,27); G=[]; y=r.randint(10,26); prev=[]; tab=r.random()<.3
    if r.random()<.6: 
        t=phrase(r,T,r.randint(2,5)); m=round(n*1.2)
        if p.w(t,m)<W-40: G.append([[t,p.draw(d,(W-p.w(t,m))/2,y,t,m,r.choice(['black',(0,51,102)]))]]); y+=round(m*1.35)+r.randint(12,30)
    nc=r.randint(2,4)
    while y<H-90 and sum(map(len,G))<38:
        c=nc if tab else r.randint(1,4); gap=0 if tab else r.randint(16,50); cw=(W-20-gap*(c+1))/c; row=[]
        for i in range(c):
            m=max(13,n+r.randint(-2,1)); lst=r.random()<.3; items=[phrase(r,T) for _ in range(r.randint(2,4) if lst else 1)]; bl=r.choice(['• ','▪ ','- ','']) if lst else ''; L=[(bl if j==0 else '')+q for t in items for j,q in enumerate(wrap(p,t,m,cw-34-p.w(bl,m)))][:7]
            if max(p.w(q,m) for q in L)>cw-14: continue
            row.append((i,L,m,'left' if lst or r.random()<.3 else 'center'))
        if not row: continue
        hh=max(len(L)*round(m*1.28) for _,L,m,_ in row)+r.randint(12,28)
        if y+hh>H-8: break
        now=[]
        for i,L,m,al in row:
            x0=10+gap+i*(cw+gap); fill,ink=r.choice(ml.mt.FILL); box=[x0,y,x0+cw,y+hh]; col=r.choice(['black',(90,90,90),(54,95,145)])
            if tab: ink='black'; d.rectangle(box,outline=(110,110,110))
            elif r.random()<.12: ink='black'
            elif r.random()<.65: d.rectangle(box,fill=fill,outline=col,width=r.randint(1,3))
            else: d.rounded_rectangle(box,radius=min(16,hh/3),fill=fill,outline=col,width=2)
            lh=round(m*1.28); ty=y+(hh-len(L)*lh)/2; G.append([[q,p.draw(d,x0+8 if al=='left' else x0+(cw-p.w(q,m))/2,ty+j*lh,q,m,ink)] for j,q in enumerate(L)]); now.append((x0+cw/2,y,y+hh))
        if not tab and prev:
            for cx,a,_ in now: q=min(prev,key=lambda v:abs(v[0]-cx)); d.line([(q[0],q[2]),(cx,a)],fill='black',width=2)
        prev=now; y+=hh+(0 if tab else r.randint(22,50))
    if r.random()<.55:
        m=max(12,n-r.randint(2,5)); y+=14
        for _ in range(r.randint(1,4)):
            L=wrap(p,foot(r,T),m,W-60)
            if y+len(L)*round(m*1.3)>H-4: break
            G.append([[q,p.draw(d,16,y+j*round(m*1.3),q,m,(40,40,40))] for j,q in enumerate(L)]); y+=len(L)*round(m*1.3)+3
    return im.crop((0,0,W,min(H,round(max(q[3] for b in G for _,q in b))+r.randint(8,30)))),G
def soften(r,im,G):                                 # мылим не сильнее, чем в книгах: поднятую цифру ещё можно разобрать
    h=sorted(q[3]-q[1] for b in G for _,q in b); h=h[len(h)//4]; k=r.random()
    if k<.4: z=min(1,r.uniform(12.5,18)/h); a=im.resize((round(im.width*z),round(im.height*z)),r.choice([Image.BILINEAR,Image.BICUBIC,Image.LANCZOS])); return a.resize(im.size,Image.BICUBIC)
    if k<.65: q=io.BytesIO(); im.save(q,'JPEG',quality=r.randint(45,85)); return Image.open(io.BytesIO(q.getvalue())).convert('RGB')
    return im
if __name__=='__main__':
    seed,N=int(sys.argv[1]),int(sys.argv[2]); r=random.Random(seed); import eval_five_steps as E, text_repair as tr
    gold={tr.bare(g['text']) for X in E.GOLD.values() for g in X}; T=[re.sub('[⁰¹²³⁴-⁹ªᵃ-ᶿ]','',t) for t in (json.loads(l)['text'] for l in open(mk.R/'work/reading/train/train.jsonl',encoding='utf-8')) if 1<len(t)<230 and not(len(tr.bare(t))>12 and tr.bare(t) in gold)]; T=[t for t in T if t.strip() and not re.search(r'(?<=[а-яё%)*])\d',t)]; OK=mt.HAVE|set(SUP)|set(LOW); D=[]; c=collections.Counter(); show=[]
    while len(D)<N:
        im,G=scheme(r,T); G=[[[ml.one(t),q] for t,q in b if t.strip()] for b in G]; A=[q for b in G for _,q in b]
        if any(ch not in OK and ord(ch) not in mt.HAVE for b in G for t,_ in b for ch in t): c['нет знака']+=1; continue
        if len(A)<5 or any(q[0]<0 or q[1]<0 or q[2]>im.width or q[3]>im.height for q in A) or any(mk.it2(a,b)>.2*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])) for i,a in enumerate(A) for b in A[:i]): c['отброшено']+=1; continue
        G=[[[plain(t),q] for t,q in b] for b in G]; im=soften(r,im,G); nm=f'{seed}_sup_{len(D):05}.png'; im.save(mk.OUT/nm); D.append({'file':nm,'kind':'sup','size':im.size,'blocks':[[[t,[round(float(v),1) for v in q]] for t,q in b] for b in G]}); c['рисунков']+=1; c['строк']+=len(A); c['со сноской']+=sum(bool(re.search(f'[{SUP}]',t)) for b in G for t,_ in b)
        if len(show)<6: show.append((im,G))
    (mk.OUT/f'{seed}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(seed,dict(c))
    if len(sys.argv)>3:
        O=Image.new('RGB',(2000,2100),'gray')
        for i,(im,G) in enumerate(show):
            a=im.copy(); d=ImageDraw.Draw(a); [d.rectangle(q,outline='red') for b in G for _,q in b]; a.thumbnail((990,690)); O.paste(a,(i%2*1000,i//2*700))
        O.save(sys.argv[3]); [print(' | '.join(t for t,_ in b)) for b in show[0][1]]
