"""用重排分数决定证据前缀长度，按正文 Token 预算截断。"""
import tiktoken

DEFAULT_K = 3
MAX_K = 6
TOKEN_BUDGET = 1800


def choose_k(scores: list, lengths: list[int], budget: int = TOKEN_BUDGET) -> tuple[int, str]:
    """仅对降序 [0,1] 分数启用分差规则。缺分时保留原排名的前三条。"""
    n = min(len(lengths), MAX_K)
    k, reason = min(DEFAULT_K, n), "base"
    if (len(scores) != len(lengths) or any(type(s) not in (int, float) or not 0 <= s <= 1 for s in scores)
            or any(a < b for a, b in zip(scores, scores[1:]))):
        reason = "no_score"
    elif n >= 3:
        # 前两名中出现明显断层，且第三名分数不高，缩至两条。
        if max(scores[0] - scores[1], scores[1] - scores[2]) >= 0.22 and scores[2] < 0.65:
            k, reason = 2, "gap"
        else:
            # 只追加与第三名接近的候选，防止小分差逐步累积到低分尾部。
            while k < n and scores[k] >= 0.35 and scores[2] - scores[k] <= 0.12:
                k, reason = k + 1, "close"
    for i, length in enumerate(lengths[:k]):
        budget -= length
        if budget < 0:
            return i, "budget"
    return k, reason


def token_lengths(texts):
    """编码表不可用时用 UTF-8 字节数作为保守上界，不让检索中断。"""
    try:
        encoder = tiktoken.get_encoding("cl100k_base")
    except (OSError, ValueError):
        return [len(text.encode("utf-8")) for text in texts]
    return [len(encoder.encode_ordinary(text)) for text in texts]
