from __future__ import annotations
from rich import print
from physmaster.rag.simple_rag import SimpleRAG

if __name__ == "__main__":
    rag = SimpleRAG("data/landau")
    rag.load()
    hits = rag.retrieve("harmonic oscillator energy drift omega dt", top_k=3)
    print(hits)