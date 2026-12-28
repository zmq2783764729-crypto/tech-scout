import tiktoken


def count_tokens(text: str) -> int:
    """计算单段文本的Token数量"""

    if not text:
        return 0

    encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode_ordinary(text))


def count_history_tokens(summary: str, messages: list[dict]) -> int:
    """计算历史摘要和对话正文的Token总数"""

    # 计算历史摘要的Token数量
    total = count_tokens(summary)

    # 累加每条历史消息的Token数量
    for message in messages:
        total += count_tokens(message["content"])

    return total


if __name__ == "__main__":
    summary = ""

    messages = [
        {"role": "user", "content": "什么是 RAG？"},
        {"role": "assistant", "content": "RAG 是检索增强生成。"},
    ]

    total = count_history_tokens(summary, messages)

    print("历史消息Token总数：", total)