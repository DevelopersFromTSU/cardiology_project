---
base_model: ATH-MaaS/OvisOCR3
library_name: peft
tags: [lora]
---

# Чтение рисунков целиком: добавка LoRA к OvisOCR3

Получает весь рисунок, возвращает строки с координатами. Детектор блоков не нужен.
27 проверочных рисунков: 114 блоков из 121 без ошибок. Как обучали и все замеры — `docs/PICTURES_AND_JOINTS.md`, раздел 2.

К конвейеру не подключена. Нужны видеокарта от 4 ГБ и веса `ATH-MaaS/OvisOCR3` (1,7 ГБ, Hugging Face). Пример, запуск из папки `kb/scripts/reading/ovis`:

```python
import spotlib as S, torch
from PIL import Image
from peft import PeftModel

pr, m = S.load("ovis")
m = PeftModel.from_pretrained(m, str(S.R / "models/reading/ovis456")).merge_and_unload().eval()
im = Image.open("рисунок.png").convert("RGB")
x = S.inputs("ovis", pr, [im], 1536).to("cuda")
with torch.inference_mode():
    g = m.generate(**x, max_new_tokens=4500, do_sample=False, use_cache=True)
raw = pr.tokenizer.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
for block in S.parse("ovis", raw, *im.size):
    for text, box in block:
        print(box, text)
```
