# logger.py
from __future__ import annotations
import csv, os
from typing import Dict, Any, Iterable

class CSVLogger:
    def __init__(self, path: str, fieldnames: Iterable[str]):
        self.path = path
        self.fieldnames = list(fieldnames)
        self._init_file()

    def _init_file(self):
        is_new = not os.path.exists(self.path)
        self._f = open(self.path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.fieldnames)
        if is_new:
            self._w.writeheader()
            self._f.flush()        

    def write(self, row: Dict[str, Any]):
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()