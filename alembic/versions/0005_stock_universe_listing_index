"""add listing index on stock_universe_members (universe, is_current, symbol)

Backs GET /api/scanners/stocks: filter on universe + is_current and order by
symbol without a sort step. Index-only, no schema/data change.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-02

"""

from typing import Sequence, Union

from alembic import op

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ix_stock_universe_members_listing",
        "stock_universe_members",
        ["universe", "is_current", "symbol"],
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_stock_universe_members_listing",
        table_name="stock_universe_members",
        if_exists=True,
    )
