# обычная OCR одной строки двумя моделями: (PP-OCRv5 eslav, PP-OCRv6 cyrillic с запасом ширины)
import os
import numpy as np, yaml, onnxruntime as ort
from pathlib import Path
from PIL import Image
H=Path(os.environ.get('HF_HOME',Path.home()/'.cache/huggingface'))/'hub'; M=[]
for d,pad in ((next((H/'models--PaddlePaddle--eslav_PP-OCRv5_mobile_rec_onnx/snapshots').iterdir()),False),(next((H/'models--metrika-labs--PP-OCRv6_medium_rec_cyrillic_onnx/snapshots').iterdir()),True)):
    o=ort.SessionOptions(); o.intra_op_num_threads=2; o.log_severity_level=3; M.append((ort.InferenceSession(str(d/'inference.onnx'),o,providers=['CPUExecutionProvider']),['']+[str(c) for c in yaml.safe_load((d/'inference.yml').read_text(encoding='utf-8'))['PostProcess']['character_dict']]+[' '],pad))
def read(im):
    w=max(16,round(im.width*48/im.height)); r=[]
    for s,ch,pad in M:
        x=(np.asarray(im.convert('RGB').resize((w,48),Image.BILINEAR if pad else Image.BICUBIC))[:,:,::-1].astype('float32')/127.5-1).transpose(2,0,1)[None]
        if pad: z=np.zeros((1,3,48,max(640,round(1.5*w))),'float32'); z[...,:w]=x; x=z
        i=s.run(None,{s.get_inputs()[0].name:x})[0][0].argmax(1); r.append(''.join(ch[i[k]] for k in range(len(i)) if i[k] and (k==0 or i[k]!=i[k-1])))
    return r
