from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class HashedEmbedding:
    dim: int = 384

    def embed(self, text: str) -> List[float]:
        """
        Deterministic, dependency-free embedding.

        How it works:
        - Tokenize on simple whitespace/punctuation boundaries.
        - Hash each token into a fixed-size vector (feature hashing).
        - Use signed counts + L2 normalize.
        """
        if not text or not text.strip():
            return [0.0] * self.dim

        vec = [0.0] * self.dim
        # Simple tokenization: lower + split on whitespace; also strip punctuation-ish edges.
        for raw in text.lower().split():
            tok = raw.strip(".,;:!?()[]{}<>\"'`~@#$%^&*-+=|/\\")
            if not tok:
                continue
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec
