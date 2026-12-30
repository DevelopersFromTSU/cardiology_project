# верно ли записаны сноски и степени: python supscore.py ovis:ovis2 paddle:paddle2_last ... -> 25 настоящих мест на проверочных рисунках (сверены глазами) и ложные сноски
#   sup_<имя>.json (если есть) – то же на 16 нарисованных рисунках из набора 63
import sys,json,re,difflib
import spotlib as S, text_repair as tr
SU='⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᶠᵍ'; marks=lambda t:''.join(c for c in t if c in SU); bare=tr.bare
G=[('гипертония','F001','Распространенность 6-14%¹'),('гипертония','F001','Генерализованный атеросклероз²'),('гипертония','F001','Лечение³,⁴'),('гипертония','F014','оптимальные/максимальные дозы иАПФ/БРА+диуретик+АК¹, подтвержденное амбулаторными методами (СМАД/ДМАД)'),('гипертония','F014','рСКФ ≥30 мл/мин/1,73м²'),('гипертония','F014','рСКФ <30 мл/мин/1,73м²'),('гипертония','F014','I.Спиронолактон**³'),('гипертония','F014','Добавить:²'),('гипертония','F014','При СКФ >40 мл/мин/1,73 м²'),('гипертония','F004','Распространенность <1%¹'),('гипертония','F004','обследования²'),('гипертония','F004','Генетическое тестирование³'),('гипертония','F004','Лечение⁴'),('гипертония','F004','Дальнейшее наблюдение⁵'),('Фибр','F010','тромбоцитов≤ 50 x10⁹/л'),('гипертония','F011','мл/мин/1,73м² можно'),('гипертония','F011','мл/мин/1,73м²'),('гипертония','F011','рСКФ <30 мл/мин/1,73м²'),('гипертония','F011','иАПФ/БРА¹ + АК или'),('гипертония','F011','Т/ТП² диуретик'),('гипертония','F011','I.Спиронолактон**³ (25-50'),('Желуд','F002','кровообращения¹'),('Желуд','F002','< 30 минут²'),('Желуд','F002','¹ - Неэффективность расширенной СЛР:'),('Желуд','F002','² От предполагаемого момента ВОК до')]
for a in sys.argv[1:]:
    if a=='-v': continue
    kind,name=a.split(':'); D=json.loads((S.R/f'work/reading/spot_{name}.json').read_text(encoding='utf-8')); X={k:[t for b in S.parse(kind,v['raw'],*v['size']) for t,_ in b] for k,v in D.items()}; ok=0; bad=[]; used=set()
    for b,f,t in G:
        k=next(k for k in X if b in k and k.endswith('|'+f)); near=lambda s:difflib.SequenceMatcher(None,bare(s),bare(t)).ratio()
        L=[(near(s),marks(s)==marks(t),i) for i,s in enumerate(X[k]) if (k,i) not in used]; m=max(L) if L else (0,0,0)
        if m[0]>.8: used.add((k,m[2])); s=X[k][m[2]]; ok+=marks(s)==marks(t); marks(s)!=marks(t) and bad.append((t[-40:],s[-40:]))
        else: bad.append((t[-40:],'не найдено'))
    fake=[(k[-4:],s) for k,L in X.items() for i,s in enumerate(L) if marks(s) and (k,i) not in used]; print(f'{name}: настоящие сноски верно {ok} из {len(G)}, ложных {len(fake)}',fake[:6])
    if '-v' in sys.argv: [print('    ',*x,sep=' | ') for x in bad]
    p=S.R/f'work/reading/sup_{name}.json'
    if p.exists():
        Z={x['file']:x for x in (json.loads(l) for l in open(S.R/'work/reading/spot_train/63.jsonl',encoding='utf-8'))}; n=o=pn=po=0; ex=[]
        for f,v in json.loads(p.read_text(encoding='utf-8')).items():
            L=[(s,q) for b in S.parse(kind,v['raw'],*v['size']) for s,q in b]
            for t,q in ((t,q) for b in Z[f]['blocks'] for t,q in b):
                c=[(abs(s[1][0]-q[0])+abs(s[1][1]-q[1])+abs(s[1][3]-q[3]),s[0]) for s in L]; s=min(c)[1] if c and min(c)[0]<40 else ''
                if marks(t): n+=1; o+=marks(s)==marks(t); marks(s)!=marks(t) and ex.append((t[-30:],s[-30:]))
                elif re.search(r'\d',t): pn+=1; po+=not marks(s) and bare(s)==bare(t)
        print(f'   нарисованные: сноски верно {o} из {n}, обычные цифры верно {po} из {pn}'); '-v' in sys.argv and [print('    ',*x,sep=' | ') for x in ex[:25]]
