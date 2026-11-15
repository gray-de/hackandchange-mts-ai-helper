"""подключение ядра: closed_at у диалога, mode и latency_ms у реплик, необязательные ФИО и компания

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-14
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # sessions: «Новый диалог» закрывает старый; поля заявки теперь собирает форма (POST /api/lead)
    op.add_column("sessions", sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True))
    op.drop_column("sessions", "lead_fields")

    # messages: режим ответа и время
    op.add_column("messages", sa.Column("mode", sa.String(16), nullable=True))
    op.add_column("messages", sa.Column("latency_ms", sa.Float(), nullable=True))

    # leads: обязателен только телефон; full_name -> name
    op.alter_column("leads", "full_name", existing_type=sa.String(255), nullable=True)
    op.alter_column("leads", "full_name", new_column_name="name", existing_type=sa.String(255))
    op.alter_column("leads", "company", existing_type=sa.String(255), nullable=True)


def downgrade() -> None:
    op.execute("UPDATE leads SET company = '' WHERE company IS NULL")
    op.execute("UPDATE leads SET name = '' WHERE name IS NULL")
    op.alter_column("leads", "company", existing_type=sa.String(255), nullable=False)
    op.alter_column("leads", "name", new_column_name="full_name", existing_type=sa.String(255))
    op.alter_column("leads", "full_name", existing_type=sa.String(255), nullable=False)

    op.drop_column("messages", "latency_ms")
    op.drop_column("messages", "mode")

    op.add_column(
        "sessions", sa.Column("lead_fields", sa.JSON(), nullable=False, server_default="{}")
    )
    op.drop_column("sessions", "closed_at")
