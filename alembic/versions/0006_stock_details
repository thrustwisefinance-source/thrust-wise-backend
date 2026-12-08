"""stock details + scanner inputs on stock_fundamentals_snapshots

Adds nullable columns to the EXISTING snapshot table (no new table):
typed forward_pe / trailing_pe / debt_to_equity_provider_value for the Set 3
scanner, a structured details_json payload for GET /api/scanners/stocks/{symbol},
refresh bookkeeping, and an index on fetched_at for staleness queries.

All additive and nullable => metadata-only on PostgreSQL; existing rows read
back NULL (== "not yet extracted", see the model docstring) and are filled the
next time that symbol is refreshed. IF NOT EXISTS keeps it safe if
AUTO_CREATE_TABLES/create_all or a manual ALTER already added a column.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-07

"""

from typing import Sequence, Union

from alembic import op

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = [
    ("forward_pe", "DOUBLE PRECISION"),
    ("trailing_pe", "DOUBLE PRECISION"),
    ("debt_to_equity_provider_value", "DOUBLE PRECISION"),
    ("details_json", "TEXT"),
    ("details_schema_version", "INTEGER"),
    ("last_refresh_attempt_at", "TIMESTAMP WITH TIME ZONE"),
    ("last_refresh_error", "VARCHAR(300)"),
]


def upgrade() -> None:
    for name, ddl_type in _COLUMNS:
        op.execute(
            "ALTER TABLE stock_fundamentals_snapshots "
            f"ADD COLUMN IF NOT EXISTS {name} {ddl_type}"
        )
    op.create_index(
        "ix_stock_fundamentals_snapshots_fetched_at",
        "stock_fundamentals_snapshots",
        ["fetched_at"],
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_stock_fundamentals_snapshots_fetched_at",
        table_name="stock_fundamentals_snapshots",
        if_exists=True,
    )
    for name, _ in reversed(_COLUMNS):
        op.execute(
            f"ALTER TABLE stock_fundamentals_snapshots DROP COLUMN IF EXISTS {name}"
        )
