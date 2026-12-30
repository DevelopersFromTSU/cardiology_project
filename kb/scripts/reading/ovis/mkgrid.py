# матрицы риска, похожие на книжные SCORE2: возраст в капсулах посередине, цветные полосы, легенда сбоку, до 24 рядов. python mkgrid.py <зерно> <сколько> [лист.png]
#   числа случайные; настоящие таблицы и их значения не используются
import sys,json,random,collections
import mktypes as T, mktrain as mk, mklines as ml
from PIL import Image,ImageDraw
put,left,turned,u,ft=T.put,T.left,T.turned,T.u,T.ft; RED,OR,GR=(150,45,45),(245,140,50),(60,170,125)
def grid(r):
    F=r.choice(ml.FN); G2=r.choice(ml.FN); s=r.randint(26,40); fn=ft(F,max(12,int(s*r.uniform(.5,.66)))); fl=ft(G2,r.randint(13,19)); fb=ft(G2,r.randint(17,28)); fh=ft(F,r.randint(11,15)); ny=r.choice([3,4,4,5,5,6]); per=4; gx=r.randint(12,50); nx=r.choice([4,4,4,2]); dec=r.random()<.15; sx=s*(r.uniform(1.6,2.2) if dec or (nx==2 and r.random()<.5) else 1); mid=r.randint(70,120); age=r.random()<.85
    head=r.random()<.8; slant=r.random()<.6; second=r.random()<.6; vert=r.random()<.4; leg=r.random()<.35; x0=(60 if vert else 16); lw=round(fl.getlength('160-179'))+r.randint(24,70); gw=4*sx; X=[]; x=x0+lw+r.randint(10,30)
    for i in range(nx):
        if i==nx//2 and age: mx=x+mid/2-gx/2; x+=mid
        X.append(x); x+=gw+gx
    W0=round(x+10); W=W0+(r.randint(300,420) if leg else 0); y=14; G=[]; y0=(150 if head else 20)+(70 if slant else 0)+(24 if second else 0)+r.randint(0,30); H=round(y0+ny*per*s+r.randint(6,40)); im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); pale=r.choice([[(225,205,230),'white',(215,210,235),'white'],['white']*2,[(240,240,248),'white']])
    for j in range(ny): d.rectangle([x0,y0+j*per*s,W0-8,y0+(j+1)*per*s],fill=pale[j%len(pale)])
    if r.random()<.7: d.rounded_rectangle([x0,y0-40,x0+lw,H-4],10,outline=(170,170,170)); d.rounded_rectangle([X[0]-10,y0-40,W0-6,H-4],10,outline=(170,170,170))
    if age:
        d.rectangle([mx-14,y0-(20 if r.random()<.5 else 0),mx+14,H-3],fill=r.choice([(190,165,215),(200,140,190),(175,185,220)])); a0=r.choice([85,80,70,65,60])
        if r.random()<.35: G.append([[t,put(d,mx,y0+10+k*17,t,fh,'white')] for k,t in enumerate(r.choice([('Age','(y)'),('Возраст','(лет)')]))])
        for j in range(ny): yy=y0+(j+.5)*per*s+r.choice([0,0,4]); t=f'{a0-5*j}-{a0-5*j+4}'; w=fl.getlength(t)/2+12; d.rounded_rectangle([mx-w,yy-15,mx+w,yy+15],14,fill='white',outline=(215,215,225)); G.append([[t,put(d,mx,yy,t,fl,'black')]])
    if head:
        a=r.choice([('Женщины','Мужчины'),('Мужчины','Женщины')]); h=nx//2; c=lambda i:X[i]+gw/2
        for k in (0,1): xs=[c(i) for i in range(k*h,k*h+h)]; G.append([[a[k],put(d,sum(xs)/len(xs),y+14,a[k],fb,'black')]])
        if nx==4:
            for i in range(4): t=('Не курит','Курит')[i%2] if r.random()<.97 else 'Курящие'; w=min(gw/2+gx/2-3,fl.getlength(t)/2+16); d.rounded_rectangle([c(i)-w,y+40,c(i)+w,y+68],6,fill=(240,240,240)); G.append([[t,put(d,c(i),y+54,t,fl,'black')]])
        t=r.choice(['ХС неЛВП','ХС-неЛВП','Общий холестерин']); G.append([[t,put(d,mx if age else (X[0]+W0)/2,y+90,t,fl,'black')]])
    top=y0-6; dot=r.choice('..,'); st=r.choice([3,4])
    if second:
        for i in range(nx): q=[put(d,X[i]+(k+1)*sx,top-8,t,fh,'black') for k,t in enumerate(('150','200','250'))]; G.append([['150 200 250',u(q)]])
        if age and r.random()<.7: G.append([[t:=r.choice(['мг/дл','mg/dL']),put(d,mx,top-8,t,fh,'black')]])
        top-=24
    if slant:
        for i in range(nx): G.append([[t,turned(im,X[i]+(k+.5)*sx+4,top-26,t,fh,(20,20,20),r.choice([50,50,45]))] for k,t in enumerate([f'{st+k}{dot}0-{st+k}{dot}9' for k in range(4)])])
        if age and r.random()<.7: G.append([[t:=r.choice(['ммоль/л','mmol/L']),put(d,mx,top-30,t,fh,'black')]])
    t=r.choice(['SCORE2','SCORE2-OP','САД','сАД',''])
    if t: G.append([[t,put(d,x0+lw/2,y0-18,t,fl,'black')]])
    base=[r.randint(2,45) for _ in range(nx)]
    for j in range(ny):
        for a in range(per):
            yy=y0+(j*per+a+.5)*s; t=('160-179','140-159','120-139','100-119')[a]; G.append([[t,put(d,x0+lw/2,yy,t,fl,'black')]])
            for i in range(nx):
                v0=max(1,base[i]+(ny-j)*r.randint(2,5)-a*r.randint(1,4)); V=[v0]
                for _ in range(3): V.append(V[-1]+r.choice([0,1,1,2,2,3]))
                S=[f'{v/10:.1f}'.replace('.',dot) for v in V] if dec else [str(min(99,v)) for v in V]; A=[]
                for k,t in enumerate(S):
                    c=RED if V[k]>9 else OR if V[k]>3 else GR; cx=X[i]+(k+.5)*sx; q=s/2-1; r_=dec and (200,215,240); d.ellipse([cx-q,yy-q,cx+q,yy+q],fill=r_ or c); A.append(put(d,cx,yy,t,fn,'black' if dec else 'white'))
                G.append([[' '.join(S),u(A)]])
    if vert and H>330: t=r.choice(['сАД (мм рт.ст.)','САД, мм рт. ст.','Систолическое АД']); G.append([[t,turned(im,28,H/2,t,fb,(0,0,0),90)]])
    if leg:
        C=[W0+60,W0+60+r.randint(90,115)]; C.append(2*C[1]-C[0]); fz=ft(G2,r.randint(13,17)); L=[('<50 лет','50-69 лет','≥70 лет'),('<2.5%','<5%','<7.5%'),('2.5 - <7.5%','5 - <10%','7.5 - <15%'),('≥7.5%','≥10%','≥15%')]
        for a,row in enumerate(L):
            if a: d.ellipse([W0+4,14+a*34,W0+22,32+a*34],fill=(None,GR,(245,190,30),(200,0,0))[a])
            for c,t in zip(C,row):
                q=left(d,c-24,14+a*34,t,fz,'black'); G.append([[t,q]])
    return im,G
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); r=random.Random(seed); D=[]; c=collections.Counter()
    while len(D)<n:
        im,G=grid(r); A=[q for b in G for _,q in b]
        if any(q[0]<0 or q[1]<0 or q[2]>im.width or q[3]>im.height for q in A) or any(ord(z) not in T.HAVE for b in G for t,_ in b for z in t): c['отброшено']+=1; continue
        if len(D)%4==3:                                  # часть таблицы: как при чтении половинами
            h=im.height; a,b=(0,int(h*r.uniform(.5,.65))) if r.random()<.5 else (int(h*r.uniform(.35,.5)),h); K=[[[t,[q[0],q[1]-a,q[2],q[3]-a]] for t,q in B if q[1]>=a and q[3]<=b] for B in G]
            cut=[q for B in G for _,q in B if (q[1]<a<q[3]) or (q[1]<b<q[3])]
            if cut: c['отброшено, разрез по строке']+=1; continue
            im=im.crop((0,a,im.width,b)); G=[B for B in K if B]
        im=T.blur(r,im,G); nm=f'{seed}_grid2_{len(D):05}.png'; im.save(T.OUT/nm); D.append({'file':nm,'kind':'grid2','size':im.size,'blocks':[[[t,[round(float(v),1) for v in q]] for t,q in b] for b in G]}); c['строк']+=sum(map(len,G))
    (T.OUT/f'{seed}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in D),encoding='utf-8'); print(seed,len(D),dict(c))
    if len(sys.argv)>3:
        S=Image.new('RGB',(2100,1800),'gray')
        for i,x in enumerate(D[:6]):
            im=Image.open(T.OUT/x['file']); d=ImageDraw.Draw(im); [d.rectangle(q,outline=(255,0,255)) for b in x['blocks'] for _,q in b]; im.thumbnail((695,895)); S.paste(im,(i%3*700,i//3*900))
        S.save(sys.argv[3])
