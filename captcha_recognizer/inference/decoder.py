from __future__ import annotations

from typing import List

import numpy as np

from captcha_recognizer.data.labeling import Charset


def ctc_greedy_decode(logits: np.ndarray, charset: Charset) -> List[str]:
    # logits: T,B,C
    pred_ids = np.argmax(logits, axis=2)  # T,B
    results: List[str] = []
    for b in range(pred_ids.shape[1]):
        seq = pred_ids[:, b].tolist()
        # collapse repeats and remove blanks
        collapsed: List[int] = []
        prev = None
        for idx in seq:
            if idx == prev:
                continue
            collapsed.append(idx)
            prev = idx
        text = charset.decode_indices(
            [i for i in collapsed if i != charset.blank_index]
        )
        results.append(text)
    return results
