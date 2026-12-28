import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agent.telemetry import record_usage, span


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
                model = os.environ["EMBEDDING_MODEL"]
                batch = texts[start:start + 10]
                with span("embed", "embedding", model=model, items=len(batch)) as step:
                    response = await client.embeddings.create(
                        model=model, input=batch, encoding_format="float",
                    )
                    record_usage(step, getattr(response, "usage", None))

                # 按输入顺序取出模型返回的向量
                items = sorted(response.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in items)

        return vectors
