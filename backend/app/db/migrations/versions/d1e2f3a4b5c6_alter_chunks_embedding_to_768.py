"""alter chunks.embedding to vector(768) for BAAI/bge-base-en-v1.5

Revision ID: d1e2f3a4b5c6
Revises: c9d1e2f3a4b5
Create Date: 2026-12-16 23:55:00.000000

"""
from typing import Sequence, Union

from alembic import op

revision: str = "d1e2f3a4b5c6"
down_revision: Union[str, Sequence[str], None] = "c9d1e2f3a4b5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(768)")


def downgrade() -> None:
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(2048)")
