"""AnswerFeedback: thumbs up / down on console answers (#20)

Creates one new table and its two indexes; no existing table, column or row is
touched. A rating belongs to a folder and goes with it: ``ON DELETE CASCADE`` on
``folder_id``. The definition matches the ORM in db/db.py.

Idempotent (IF NOT EXISTS), like the other migrations.
"""
from typing import Sequence, Union

from alembic import op


revision: str = '20261223a0f001'
down_revision: Union[str, None] = '20261119f0b001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute('''
        CREATE TABLE IF NOT EXISTS "AnswerFeedback" (
            id SERIAL PRIMARY KEY,
            folder_id INTEGER NOT NULL REFERENCES "Folders" (id) ON DELETE CASCADE,
            answer_id UUID NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            rating INTEGER NOT NULL,
            reason VARCHAR(32),
            comment TEXT,
            rated_by VARCHAR(256),
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
            updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
        )
    ''')
    op.execute('CREATE UNIQUE INDEX IF NOT EXISTS uq_answerfeedback_folder_answer '
               'ON "AnswerFeedback" (folder_id, answer_id)')
    op.execute('CREATE INDEX IF NOT EXISTS idx_answerfeedback_created '
               'ON "AnswerFeedback" (created_at)')


def downgrade() -> None:
    op.execute('DROP TABLE IF EXISTS "AnswerFeedback"')
