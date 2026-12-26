"""Local, lexical evidence retrieval."""

import json
import re
from pathlib import Path


class KnowledgeBase:
    def __init__(self, path: str):
        path = Path(path)
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []

    def search(self, query: str, top_k=3) -> list[dict]:
        words = set(re.findall(r"\w+", query.lower()))
        scored = [(len(words & set(re.findall(r"\w+", str(entry["text"]).lower()))), entry)
                  for entry in self.entries]
        return [entry for count, entry in sorted(scored, key=lambda pair: pair[0], reverse=True)[:top_k] if count]
