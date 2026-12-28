from backend.memory.token_counter import count_history_tokens, count_tokens


def split_history(
    summary: str,
    messages: list[dict],
    history_limit: int = 12000,
    recent_budget: int = 5000,
) -> tuple[bool, list[dict], list[dict]]:
    """返回是否需要压缩、待压缩消息、保留原文的消息"""

    if not 0 < recent_budget < history_limit:
        raise ValueError("近期原文预算必须大于0且小于历史触发阈值")

    # 计算每轮完整问答的Token数量
    turn_sizes = []

    for i in range(0, len(messages), 2):
        turn = messages[i:i + 2]

        if [msg["role"] for msg in turn] != ["user", "assistant"]:
            raise ValueError("历史消息必须按 user、assistant 成对排列")

        turn_sizes.append(count_history_tokens("", turn))

    # 计算旧摘要和历史消息的Token总数
    total_tokens = count_tokens(summary) + sum(turn_sizes)

    # 未超过阈值，不需要压缩
    if total_tokens <= history_limit:
        return False, [], messages

    # 从最新一轮开始保留完整对话
    split_at = len(messages)
    used = 0

    for size in reversed(turn_sizes):
        if used + size > recent_budget:
            break

        used += size
        split_at -= 2

    # 超过阈值，需要进行摘要压缩
    return True, messages[:split_at], messages[split_at:]


if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "B"},
        {"role": "user", "content": "C"},
        {"role": "assistant", "content": "D"},
    ]

    need_summary, old, recent = split_history(
        "",
        messages,
        history_limit=3,
        recent_budget=2,
    )

    print("是否需要压缩：", need_summary)
    print("待摘要消息：", [m["content"] for m in old])
    print("保留原文：", [m["content"] for m in recent])