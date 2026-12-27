import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


# 加载项目根目录的 .env 文件
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# 读取数据库连接地址
DATABASE_URL = os.environ["TECH_SCOUT_DATABASE_URL"]

# 创建数据库连接引擎
engine = create_engine(
    DATABASE_URL,
    pool_size=5,          # 连接池常驻连接数量上限
    max_overflow=10,      # 允许额外创建的连接数量
    pool_timeout=30,      # 等待获取连接的最长时间
    pool_pre_ping=True,   # 使用连接前检查连接是否有效
    echo=False,           # 是否在控制台打印 SQL 语句
)

# 创建数据库会话工厂
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


# 为 FastAPI 提供数据库会话
def get_db():
    with SessionLocal() as db:
        yield db


# 测试数据库连接
if __name__ == "__main__":
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT current_database(), current_user")
        )
        database, user = result.one()

        print("数据库连接成功！")
        print("当前数据库：", database)
        print("当前用户：", user)