"""drop old primary key from students name

Revision ID: 41c8e5a1c12c
Revises: 19ba1c1eb97a
Create Date: 2026-07-23 16:21:30.462809

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '41c8e5a1c12c'
down_revision: Union[str, Sequence[str], None] = 'f7fcb1e47e01'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_constraint('students_pkey', 'students', type_='primary')


def downgrade() -> None:
    """Downgrade schema."""
    op.create_primary_key('students_pkey', 'students', ['name'])
