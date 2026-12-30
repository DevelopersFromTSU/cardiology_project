# общее для Paddle и OvisOCR3: вид ответа, загрузка, подготовка примера, разбор ответа. Строки блока подряд, между блоками граница.
import os,re,json,html,sys
os.environ['USE_HUB_KERNELS']='0'
from pathlib import Path
import torch
from PIL import Image
R=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R/'scripts'),str(R/'scripts/pipeline'),str(R/'scripts/eval')]
import readers as rd
import transformers; transformers.logging.set_verbosity_error()
OV,REV='ATH-MaaS/OvisOCR3','5836ee09721235682afe7229595b688e7ba750bb'      # папка с весами – переменная HF_HOME
PQ='Spotting:'; OQ='Locate and transcribe every text line in the image in natural reading order. Output one line per text line in the form `x_min,y_min,x_max,y_max text`, where the coordinates are integers scaled to [0, 1000). Separate different text blocks with an empty line. Preserve the original text exactly without translation, paraphrasing, correction, or completion.'
def order(B):                                      # блоки рядами сверху вниз, в ряду слева направо
    u=lambda b:[min(q[0] for _,q in b),min(q[1] for _,q in b),max(q[2] for _,q in b),max(q[3] for _,q in b)]; rows=[]
    for b,x in sorted(((b,u(b)) for b in B),key=lambda z:z[1][1]):
        if rows and x[1]<rows[-1][0][1][1]+.5*(rows[-1][0][1][3]-rows[-1][0][1][1]): rows[-1].append((b,x))
        else: rows.append([(b,x)])
    return [b for r in rows for b,_ in sorted(r,key=lambda z:z[1][0])]
def target(kind,B,w,h):
    q=lambda v,s,m:max(0,min(m,round(v/s*1000))); B=order(B)
    if kind=='paddle':
        def l(t,b):
            x0,y0,x1,y1=q(b[0],w,1000),q(b[1],h,1000),q(b[2],w,1000),q(b[3],h,1000); return t+''.join(f'<|LOC_{v}|>' for v in (x0,y0,x1,y0,x1,y1,x0,y1))
        return '\n\n'.join('\n'.join(l(t,b) for t,b in x) for x in B)
    return '\n\n'.join('\n'.join(f'{q(b[0],w,999)},{q(b[1],h,999)},{q(b[2],w,999)},{q(b[3],h,999)} {t}' for t,b in x) for x in B)
SYM={0xf000+k:v for k,v in {0x61:'α',0x62:'β',0x67:'γ',0x44:'Δ',0x65:'ε',0x6d:'μ',0xa3:'≤',0xb3:'≥',0xb1:'±',0xb4:'×',0xb0:'°',0xb7:'•',0xa7:'▪',0xac:'←',0xad:'↑',0xae:'→',0xaf:'↓'}.items()}      # служебные коды шрифта Symbol из текстового слоя книг -> обычные знаки
def parse(kind,raw,w,h):                           # -> [[(текст, рамка)]] по блокам
    out=[]; raw=raw.translate(SYM)
    if kind=='paddle':
        for g in re.split(r'(?<=>)\s*\n\s*\n',raw):
            b=[]
            for m in re.finditer(r'([^\n]*?)((?:<\|LOC_\d+\|>){8})',g): c=[int(x) for x in re.findall(r'LOC_(\d+)',m[2])]; b.append((rd.plain(html.unescape(m[1])).strip(),[min(c[::2])*w/1000,min(c[1::2])*h/1000,max(c[::2])*w/1000,max(c[1::2])*h/1000]))
            out.append(b)
    else:
        for g in re.split(r'\n\s*\n',raw):
            b=[]
            for m in re.finditer(r'(?m)^\s*(\d{1,4}),(\d{1,4}),(\d{1,4}),(\d{1,4}) (.*)$',g): c=[int(m[k]) for k in (1,2,3,4)]; b.append((rd.plain(m[5]).strip(),[c[0]*w/1000,c[1]*h/1000,c[2]*w/1000,c[3]*h/1000]))
            out.append(b)
    return [[x for x in b if x[0]] for b in out if any(x[0] for x in b)]
def load(kind,v1=True):
    if kind=='paddle': return rd.paddlevl_load(str(R/'models/reading/v1') if v1 else None)
    from transformers import AutoModelForImageTextToText,AutoProcessor
    return AutoProcessor.from_pretrained(OV,revision=REV),AutoModelForImageTextToText.from_pretrained(OV,revision=REV,dtype=torch.bfloat16).to('cuda').eval()
def size(kind,im,tokens):                          # подгоняем картинку сами: мелкие увеличиваем до 2 раз, крупные уменьшаем до предела; tokens по 28x28 (paddle) или 32x32 (ovis)
    c=28 if kind=='paddle' else 32; k=min(2.,(tokens*c*c/(im.width*im.height))**.5); return im.resize((max(c*2,round(im.width*k)),max(c*2,round(im.height*k))),Image.LANCZOS if k<1 else Image.BICUBIC)
def inputs(kind,pr,ims,tokens,prompt=None):
    lim={'size':{'shortest_edge':28*28*16,'longest_edge':(tokens+80)*28*28}} if kind=='paddle' else {'size':{'shortest_edge':32*32*16,'longest_edge':(tokens+80)*32*32}}; pr.tokenizer.padding_side='left'
    return pr.apply_chat_template([[{'role':'user','content':[{'type':'image','image':size(kind,im.convert('RGB'),tokens)},{'type':'text','text':prompt or (PQ if kind=='paddle' else OQ)}]}] for im in ims],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',padding=len(ims)>1,**({} if kind=='paddle' else {'enable_thinking':False}),images_kwargs=lim)
