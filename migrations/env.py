from alembic import context

from backend.database.base import Base
from backend.database.connection import engine
from backend.history import turns

# 导入全部ORM模型，使其注册到Base.metadata中
import backend.models


# 获取所有ORM模型的表结构
target_metadata = Base.metadata

# 暂时保留旧版问答记录表，避免自动迁移时被删除
turns.to_metadata(target_metadata)


def run_migrations_online():
    """连接数据库并执行迁移"""

    with engine.connect() as connection:

        # 配置数据库连接和目标表结构
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        # 在事务中执行数据库迁移
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()