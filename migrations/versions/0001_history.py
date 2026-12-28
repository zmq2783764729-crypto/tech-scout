"""保存会话和已完成的问答。"""
from alembic import op
import sqlalchemy as sa

revision = "0001_history"
down_revision = None


def upgrade():
    op.create_table("conversations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner", sa.String(64), nullable=False, index=True),
        sa.Column("title", sa.String(100), nullable=False))
    op.create_table("turns",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id"), nullable=False, index=True),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("report", sa.JSON, nullable=False))


def downgrade():
    op.drop_table("turns")
    op.drop_table("conversations")
