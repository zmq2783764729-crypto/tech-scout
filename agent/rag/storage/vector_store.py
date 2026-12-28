import os
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

from agent.schemas import Chunk


load_dotenv(Path(__file__).resolve().parents[3] / ".env")

# 多用户私人知识库集合
PRIVATE_COLLECTION = "tech_private_v1"


class VectorStore:
    """默认使用私人知识库，只有离线评测显式启用独立模式"""

    def __init__(
        self,
        *,
        user_id: int | None = None,
        document_id: str | None = None,
        evaluation: bool = False,
    ):
        if evaluation:
            if user_id is not None or document_id is not None:
                raise ValueError("评测模式不能绑定私人数据")
        elif type(user_id) is not int or user_id <= 0:
            raise ValueError("私人知识库必须提供有效用户 ID")

        self.user_id = user_id

        self.document_id = (
            str(UUID(document_id))
            if document_id is not None
            else None
        )

        # 旧集合只供离线评测读取
        shared = os.getenv("MILVUS_COLLECTION", "tech_docs_v1")

        if shared == PRIVATE_COLLECTION:
            raise ValueError("评测集合与私人集合不能同名")

        self.collection_name = (
            PRIVATE_COLLECTION if user_id is not None else shared
        )

        # 创建Milvus客户端
        self.client = MilvusClient(
            uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
            token=os.getenv("MILVUS_TOKEN", ""),
            db_name="default",
            timeout=30,
        )

    @property
    def search_filter(self) -> str:
        """根据当前用户生成向量检索过滤条件"""

        if self.user_id is None:
            return ""

        return f"user_id == {self.user_id}"

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        """写入文本分块及向量"""

        if len(chunks) != len(vectors):
            raise ValueError("分块数量和向量数量不一致")

        if not chunks:
            return

        # 离线评测可以读取旧集合，但只能向独立的评测集合写入。
        if self.user_id is None and self.collection_name == os.getenv("MILVUS_COLLECTION", "tech_docs_v1"):
            raise ValueError("旧公共知识库已停止写入")

        # 私人文档写入时必须绑定文档ID
        if self.user_id is not None and not self.document_id:
            raise ValueError("私人文档写入时必须指定document_id")

        # 首次写入时自动创建集合
        if not self.client.has_collection(self.collection_name):

            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=len(vectors[0]),
                primary_field_name="chunk_id",
                id_type=DataType.VARCHAR,
                max_length=64,
                auto_id=False,
                metric_type="COSINE",
                enable_dynamic_field=True,
                consistency_level="Strong",
            )

        rows = []

        for chunk, vector in zip(chunks, vectors):

            # 将Chunk对象转换为字典
            row = chunk.model_dump()
            row["vector"] = vector

            # 私人知识库增加用户和文档归属
            if self.user_id is not None:

                identity = (
                    f"{self.user_id}:"
                    f"{self.document_id}:"
                    f"{chunk.chunk_id}"
                )

                # 生成用户和文档隔离的分块主键
                row["chunk_id"] = sha256(
                    identity.encode()
                ).hexdigest()

                row["user_id"] = self.user_id
                row["document_id"] = self.document_id

            rows.append(row)

        # 批量写入Milvus
        self.client.upsert(
            collection_name=self.collection_name,
            data=rows,
        )
