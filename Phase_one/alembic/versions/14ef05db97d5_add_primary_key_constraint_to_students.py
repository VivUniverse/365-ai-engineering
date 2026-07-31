"""add primary key constraint to students

Revision ID: 14ef05db97d5
Revises: 19ba1c1eb97a
Create Date: 2026-07-23 15:52:19.412321

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '14ef05db97d5'
down_revision: Union[str, Sequence[str], None] = '41c8e5a1c12c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_primary_key('pk_students', 'students', ['id'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('pk_students', 'students', type_='primary')
