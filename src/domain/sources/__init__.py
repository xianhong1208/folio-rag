"""Folder sources (#21, #22): places a folder's files are synced from.

- ``base``: what every source kind provides (a listing of items with a change token,
  and a way to read one item).
- ``directory``: a directory on the server, under a root listed in config.
- ``plan``: what one sync run does with a listing (add, update, keep, remove), with
  the rules that keep a run from touching files it did not create.

The run itself (storage, database, indexing) is ``src/adapter/source_sync.py``.
"""
