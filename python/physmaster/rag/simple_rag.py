from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

_WORD = re.compile(r"[A-Za-z0-9_\-]+")

def _tokenize(s: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(s)}

@dataclass
class RagDoc:
    doc_id: str
    path: str
    text: str
    tokens: set[str]

class SimpleRAG:
    """
    最小可用 RAG：
    - 读取 data/landau/priors 与 data/landau/library 下所有 .md/.txt
    - 用 token overlap 作为粗糙评分
    - 返回 top_k 段落 snippet
    """
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.docs: List[RagDoc] = []

    def load(self) -> None:
        self.docs.clear()
        for sub in ["priors", "library", "methodology"]:
            d = os.path.join(self.base_dir, sub)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not (fn.endswith(".md") or fn.endswith(".txt")):
                    continue
                path = os.path.join(d, fn)
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                doc_id = f"{sub}/{fn}"
                self.docs.append(RagDoc(doc_id=doc_id, path=path, text=text, tokens=_tokenize(text)))

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, str]]:
        qtok = _tokenize(query)
        scored = []
        for doc in self.docs:
            score = len(qtok & doc.tokens)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for _, doc in scored[:top_k]:
            # snippet：取前 600 字符（够用即可）
            snippet = doc.text.strip().replace("\n\n", "\n")[:600]
            out.append((doc.doc_id, snippet))
        return out