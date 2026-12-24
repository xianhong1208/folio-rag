"""FolderSources, SourceItems and Files.source_id: folder sources (#21, #22)

Two new tables and one new nullable column; no existing row changes:

- ``FolderSources``: where a folder's files are synced from (kind + settings), who
  added it and the last run's outcome. Goes with its folder (ON DELETE CASCADE).
- ``SourceItems``: one row per listed item: its key (relative path), the file it
  became, its change token, how many complete listings in a row missed it and the
  last error. Goes with its source (CASCADE); a deleted file only clears ``file_id``.
- ``Files.source_id``: the source that created the file. Every existing file is an
  upload and keeps NULL. Removing a source keeps its files (ON DELETE SET NULL).

Idempotent (IF NOT EXISTS), like the other migrations. The definition matches the ORM
in db/db.py.
"""
from typing import Sequence, Union

from alembic import op


revision: str = '20261224a0f001'
down_revision: Union[str, None] = '20261223a0f001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute('''
        CREATE TABLE IF NOT EXISTS "FolderSources" (
            id SERIAL PRIMARY KEY,
            folder_id INTEGER NOT NULL REFERENCES "Folders" (id) ON DELETE CASCADE,
            kind VARCHAR(32) NOT NULL,
            config JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_by VARCHAR(256),
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
            last_run_at TIMESTAMP WITH TIME ZONE,
            last_status VARCHAR(32),
            last_result JSONB
        )
    ''')
    op.execute('CREATE INDEX IF NOT EXISTS idx_foldersources_folder '
               'ON "FolderSources" (folder_id)')
    op.execute('''
        CREATE TABLE IF NOT EXISTS "SourceItems" (
            id SERIAL PRIMARY KEY,
            source_id INTEGER NOT NULL REFERENCES "FolderSources" (id) ON DELETE CASCADE,
            item_key TEXT NOT NULL,
            file_id UUID REFERENCES "Files" (id) ON DELETE SET NULL,
            version VARCHAR(255),
            miss_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT
        )
    ''')
    op.execute('CREATE UNIQUE INDEX IF NOT EXISTS uq_sourceitems_source_key '
               'ON "SourceItems" (source_id, item_key)')
    op.execute('CREATE INDEX IF NOT EXISTS idx_sourceitems_file_id '
               'ON "SourceItems" (file_id)')
    op.execute('ALTER TABLE "Files" ADD COLUMN IF NOT EXISTS source_id INTEGER '
               'REFERENCES "FolderSources" (id) ON DELETE SET NULL')
    op.execute('CREATE INDEX IF NOT EXISTS idx_files_source_id ON "Files" (source_id)')


def downgrade() -> None:
    op.execute('DROP INDEX IF EXISTS idx_files_source_id')
    op.execute('ALTER TABLE "Files" DROP COLUMN IF EXISTS source_id')
    op.execute('DROP TABLE IF EXISTS "SourceItems"')
    op.execute('DROP TABLE IF EXISTS "FolderSources"')
