"""Записать группы клеток (из подписей, groups_from_labels.py) в разметку data/dataset/score2.

Что делает с каждым <имя>.blocks.json:
  - большие ignore-колонки поля (по которым строились группы) убираются;
  - вместо них добавляются рамки групп с классом block (rot 0);
  - прочие рамки (подписи, мелкие ignore) не трогаются.
Старые файлы копируются в work/backup_score2_labels (если там уже есть копия, она не перезаписывается).
Столбец boxes в data/dataset/index.csv обновляется.
Запуск: python scripts/data/apply_cell_groups.py [--dry-run]
"""
import argparse, csv, glob, io, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from groups_from_labels import groups_for
from auto_cell_groups import read

SCORE2 = ROOT / "data/dataset/score2"
BACKUP = ROOT / "work/backup_score2_labels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()
    BACKUP.mkdir(parents=True, exist_ok=True)
    boxes_after = {}
    for f in sorted(glob.glob(str(SCORE2 / "*.blocks.json"))):
        p = Path(f)
        src = BACKUP / p.name if (BACKUP / p.name).exists() else p      # исходник — копия до групп (повторный запуск безопасен)
        js = json.loads(src.read_text(encoding="utf-8"))
        groups, fields, _ = groups_for(js, a.rows, read(str(p.parent / (p.name[:-12] + ".png"))).mean(axis=2))
        if not groups:
            print("пропущено (нет групп):", p.name); continue
        old = len(js["blocks"])
        field_set = {tuple(x) for x in fields}
        kept = [b for b in js["blocks"] if not (b["cls"] == "ignore" and tuple(b["box"]) in field_set)]
        new = [{"box": [int(g[0]), int(g[1]), int(g[2]), int(g[3])], "cls": "block", "rot": 0} for g in groups]
        js["blocks"] = kept + new
        js["note"] = "поле клеток размечено группами (строки САД x колонка-группа), scripts/data/apply_cell_groups.py"
        boxes_after[f"score2/{p.name[:-12]}.png"] = len(js["blocks"])
        print(f"{p.name[:58]:58s} было {old:3d} -> стало {len(js['blocks']):3d} (убрано ignore-полей {len(fields)}, добавлено групп {len(new)})")
        if not a.dry_run:
            if not (BACKUP / p.name).exists():
                shutil.copy2(p, BACKUP / p.name)
            p.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    idx = ROOT / "data/dataset/index.csv"
    if not a.dry_run and idx.exists():
        raw = idx.read_bytes()
        if not (BACKUP / "index.csv").exists():
            (BACKUP / "index.csv").write_bytes(raw)
        text = raw.decode("utf-8-sig")
        nl = "\r\n" if "\r\n" in text else "\n"
        rows = list(csv.reader(io.StringIO(text), delimiter=";"))
        head = rows[0]; ib, ifl = head.index("boxes"), head.index("file")
        changed = 0
        for r in rows[1:]:
            if r and r[ifl] in boxes_after:
                r[ib] = str(boxes_after[r[ifl]]); changed += 1
        out = io.StringIO()
        csv.writer(out, delimiter=";", lineterminator=nl).writerows(rows)
        idx.write_bytes(b"\xef\xbb\xbf" + out.getvalue().encode("utf-8"))
        print("index.csv: обновлено строк", changed)


if __name__ == "__main__":
    main()
