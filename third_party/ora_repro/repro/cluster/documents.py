"""Offset-only index. An indexable epoch is deterministic on every CP replica."""

import hashlib
import random


class Documents:
    def __init__(self, path, seed):
        self.stream = path.open("rb")
        self.seed = seed
        self.epoch = None
        self.offsets = []
        digest = hashlib.sha256()
        while True:
            offset = self.stream.tell()
            line = self.stream.readline()
            if not line:
                break
            digest.update(line)
            if line.strip():
                self.offsets.append(offset)
        if not self.offsets:
            raise ValueError("empty input")
        self.sha = digest.hexdigest()

    def __getitem__(self, index):
        epoch, pos = divmod(index, len(self.offsets))
        if self.epoch != epoch:
            self.order = self.offsets.copy()
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        self.stream.seek(self.order[pos])
        return self.stream.readline()
