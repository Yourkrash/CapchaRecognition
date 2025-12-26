from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Charset:
    # blank is always 0 for CTC
    index_to_char: List[str]
    char_to_index: Dict[str, int]

    @property
    def blank_index(self) -> int:
        return 0

    @property
    def num_classes(self) -> int:
        return len(self.index_to_char) + 1  # + blank

    def encode(self, text: str) -> List[int]:
        return [self.char_to_index[c] for c in text]

    def decode_indices(self, indices: Sequence[int]) -> str:
        chars: List[str] = []
        for idx in indices:
            if idx == self.blank_index:
                continue
            chars.append(self.index_to_char[idx - 1])
        return "".join(chars)


def infer_charset_from_filenames(image_paths: Iterable[Path]) -> Charset:
    chars = set()
    for path in image_paths:
        chars.update(list(path.stem))
    index_to_char = sorted(chars)
    char_to_index = {
        c: i + 1 for i, c in enumerate(index_to_char)
    }  # 0 reserved for blank
    return Charset(index_to_char=index_to_char, char_to_index=char_to_index)


def train_val_split(
    image_paths: Sequence[Path], val_fraction: float, seed: int
) -> Tuple[List[Path], List[Path]]:
    import random

    paths = list(image_paths)
    rnd = random.Random(seed)
    rnd.shuffle(paths)
    val_size = max(1, int(len(paths) * val_fraction))
    val_paths = paths[:val_size]
    train_paths = paths[val_size:]
    return train_paths, val_paths


def charset_from_index_to_char(index_to_char: Sequence[str]) -> Charset:
    char_to_index = {c: i + 1 for i, c in enumerate(index_to_char)}
    return Charset(index_to_char=list(index_to_char), char_to_index=char_to_index)
