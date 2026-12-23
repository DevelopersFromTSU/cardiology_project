"""Дерево книги: final/tree.json. Узлы — заголовки из оглавления; к узлу прикреплены его чанки, таблицы и картинки.
Раздел длиннее PART знаков делится на подузлы «часть N» по границам чанков; граница не ставится там, где соседние чанки
перекрываются (один абзац) или между частями одной таблицы. Резюме пишет модель роли text (summaries.py), здесь они только подставляются."""
import json
from pathlib import Path

import edits

PART = 6000


def _parts(cs):
    """Чанки раздела -> группы около PART знаков."""
    groups, cur, size = [], [], 0
    for i, c in enumerate(cs):
        prev = cs[i - 1] if i else None
        glued = prev and ((c.get("object") and c.get("object") == prev.get("object")) or
                          (c["type"] == prev["type"] == "text" and c["text"].partition("\n\n")[2].split("\n")[0] == prev["text"].split("\n")[-1]))
        if cur and size + len(c["text"]) > PART and not glued or cur and size > 2 * PART:
            groups.append(cur); cur, size = [], 0
        cur.append(c); size += len(c["text"])
    if cur:
        groups.append(cur)
    return groups


def text_of(node, by_chunk):
    return "\n".join(by_chunk[i]["text"].partition("\n\n")[2] or by_chunk[i]["text"] for i in node["chunks"])


def build(book, sects, chunks, out):
    p = Path(out) / "summaries.json"
    done = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    by_sec = {}
    for c in chunks:
        by_sec.setdefault(c["section"], []).append(c)
    by_chunk = {c["id"]: c for c in chunks}
    nodes, by_path = [], {}

    def add(title, parent, level, kind, **kw):
        n = {"id": f"N{len(nodes) + 1:03d}", "title": title, "parent": parent, "level": level, "kind": kind, "children": [], "chunks": [], "objects": [], "pages": None,
             "section": None, "chars": 0, **kw}
        nodes.append(n)
        if parent:
            next(x for x in nodes if x["id"] == parent)["children"].append(n["id"])
        return n
    for s in sects:
        parent = None
        for d in range(1, len(s["path"]) + 1):
            key = tuple(s["path"][:d])
            if key not in by_path:
                by_path[key] = add(s["path"][d - 1], parent, d, "heading")
            node = by_path[key]; parent = node["id"]
        cs = by_sec.get(s["id"], [])
        node.update(section=s["id"], pages=s["pages"], chars=node["chars"] + len(s["text"]))
        node["chunks"] += [c["id"] for c in cs]
        node["objects"] += list(dict.fromkeys(c["object"] for c in cs if c.get("object")))
        if len(s["text"]) > PART:
            gs = _parts(cs)
            for i, g in enumerate(gs, 1):
                if len(gs) > 1:
                    add(f"{s['path'][-1]} — часть {i} из {len(gs)}", node["id"], node["level"] + 1, "part", section=s["id"], chunks=[c["id"] for c in g],
                        objects=list(dict.fromkeys(c["object"] for c in g if c.get("object"))),
                        pages=[g[0]["page"], max(c.get("page_end", c["page"]) for c in g)], chars=sum(len(c["text"]) for c in g))
    ids = {n["id"]: n for n in nodes}
    for n in reversed(nodes):                                # страницы узла без своего текста — по детям
        ch = [ids[i]["pages"] for i in n["children"] if ids[i]["pages"]]
        if ch and not n["pages"]:
            n["pages"] = [min(a for a, _ in ch), max(b for _, b in ch)]
    for n in nodes:
        n["hash"] = edits.sha(n["title"] + "\n" + text_of(n, by_chunk) + "".join(ids[i]["title"] for i in n["children"]))
        n["summary"] = (done.get(n["hash"]) or {}).get("summary")
    return {"book": book, "nodes": nodes}
