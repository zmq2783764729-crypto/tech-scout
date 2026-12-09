import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI


load_dotenv(Path(__file__).resolve().parents[3] / ".env")  # 读取项目根目录的配置


class Embedder:  # 调用现成的 Embedding 模型，将文本转换为向量
    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors = []

        async with AsyncOpenAI(
            api_key=os.environ["EMBEDDING_API_KEY"],
            base_url=os.environ["EMBEDDING_BASE_URL"],
        ) as client:
            # 这个模型每次最多接收 10 条文本
            for start in range(0, len(texts), 10):
                response = await client.embeddings.create(
                    model=os.environ["EMBEDDING_MODEL"],
                    input=texts[start:start + 10],
                    encoding_format="float",
                )

                # 按输入顺序取出模型返回的向量
                items = sorted(response.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in items)

        return vectors


if __name__ == "__main__":
    texts = ["Redis 可以缓存热点数据。", "FastAPI 支持异步请求处理。"]
    vectors = asyncio.run(Embedder().embed(texts))

    print("向量数量：", len(vectors))
    print("向量维度：", len(vectors[0]))
