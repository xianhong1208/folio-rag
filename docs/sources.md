# Folder sources

[繁體中文](sources.zh-TW.md)

A folder can sync its files from a **source** instead of uploads only. A sync adds the source's
new files, replaces the content of files that changed and removes files that are gone from the
source, then indexes what it added or changed. Uploads and sources can share a folder.

Folio 1.9 ships the first kind, a **directory on the server**. URL and sitemap, Git, S3 and
WebDAV sources follow in later pull requests of the same release, and so does a schedule; for now a
sync runs when you press **Sync now** or call the REST endpoint.

## Server directories

The directories a source may read are set in the configuration only, never from the console:

```yaml
# config/retrieval.yaml
rag:
  sources:
    directory_roots: ["/srv/handbook", "/mnt/shared/policies"]
```

Empty (the default) turns directory sources off. Only a person with the admin scope (`rag:admin`,
or an admin role or API key, see [Authentication](auth.md)) can add a directory source, to a folder
they own, at or below one of the roots. The folder's owner then syncs it and can remove it.

What a directory source reads:

- the path must be absolute, without `..`, and resolve (symlinks followed) to a directory at or
  below a configured root. This is checked when the source is added and again at every sync, so
  taking a root out of the configuration stops its sources;
- the walk follows a symlink only when its target is inside that root, and visits each directory
  once;
- only regular files: FIFOs, sockets and devices are skipped, and a file is opened without
  following a symlink and checked again before it is read;
- names starting with `.` (hidden files, `.git`) are skipped, and so are file types an upload would
  refuse; a file over the upload size limit (100 MB) is listed with an error and not read;
- optional **include** and **exclude** globs: a pattern without `/` (`*.md`) matches the file name
  at any depth, one with `/` (`drafts/*`) the path from the source directory.

A file's name in the folder is its path relative to the source directory, for example
`policies/leave.md`.

## What one sync does

1. **List** the directory. A listing that could not read part of the directory (permission
   denied) is *incomplete*: that sync removes nothing.
2. **Compare** each file's change token (modification time and size) with the last sync. Files
   with the same token are not read again.
3. **Add** new files. **Read** files whose token moved and compare their SHA-256 with the stored
   one: when it differs, the content of the same file in Folio is replaced, and its id, tags,
   metadata and description stay. A file only touched (same bytes) counts as unchanged.
4. **Remove** the files that are gone from the source, after a complete listing (directories: the
   first sync that misses them). The file's chunks go with it.
5. **Index** the added and changed files in the same job. Unchanged chunks of a changed file keep
   their context line and embedding ([incremental re-indexing](how-it-works.md#features-in-detail)).
   Chunks edited by hand in a changed file are replaced by the source's text, and the file shows the
   usual "edited chunks were replaced" note.

A sync is a background job of kind `sync` on the **Jobs** page. It holds the folder like an
indexing job does: while another job runs on the folder, **Sync now** answers 409.

### Safety rules

- **A sync never deletes or rewrites a file it did not create.** Every file a source adds carries
  the source's id (`Files.source_id`), and every replace or removal checks it. A source file whose
  name is already used in the folder (an upload, or another source's file) is not added: the sync
  reports a *conflict* and leaves the existing file alone.
- **More than half at once stops.** A sync that would remove more than half of the source's
  files changes nothing and waits: the source shows *needs confirmation* and the files it would
  remove. **Review and remove** (or `confirm_removal: true`) runs it again and allows that many
  removals; if more files have gone since, it stops again. This guards against an unmounted disk or
  a wrong path emptying the folder. A source with one file counts too: removing 1 of 1 asks.
- Deleting a synced file in Folio does not delete it at the source: the next sync adds it back.
  Exclude it with a pattern, or remove it at the source.
- **Removing a source keeps its files** in the folder, as ordinary files. Delete them from the file
  list if you no longer want them.

## In the console

A folder's page has a **Sources** panel. It lists each source with its path and patterns, how many
of the folder's files it made, when it last synced and what that sync did (added, updated,
unchanged, removed, conflicts, failed), with the first conflicts and errors. **Sync now** starts a
sync and follows it; **Remove** removes the source. Admins see **+ Add directory**, with the allowed
roots; the button is off while no root is configured. The panel is hidden from a folder's owner
when the folder has no sources.

## Over REST

The routes take the console session or `Authorization: Bearer <token>` (a personal access token or
an API key), like the rest of `/api/admin/manage`. A folder you do not own is 404.

| Method and path | What it does |
|---|---|
| `GET /api/admin/manage/source-roots` | the configured roots (admin only) |
| `GET /api/admin/manage/folders/{id}/sources` | the folder's sources, with `last_status`, `last_run_at`, `last_result` and `file_count` |
| `POST /api/admin/manage/folders/{id}/sources` | add a source (admin only): `{"kind": "directory", "path": "/srv/handbook/hr", "include": ["*.md"], "exclude": ["drafts/*"]}`; 422 for a path outside the roots, 409 for a directory the folder already syncs |
| `POST /api/admin/manage/folders/{id}/sources/{sid}/sync` | Sync now (202, the job); body `{"confirm_removal": true}` after a stopped sync; 409 while the folder is busy or the source cannot run (its root was removed) |
| `DELETE /api/admin/manage/folders/{id}/sources/{sid}` | remove the source; its files stay |

`last_status` is `succeeded`, `partial` (conflicts, failed items, an incomplete listing or files
that failed to index), `failed` or `needs_confirmation`. The job's `result_summary.sync` holds the
same counts, `conflicts` and `errors` (at most 20 each) and `indexed_file_ids`.

```bash
curl -X POST -H "Authorization: Bearer $TOKEN" \
  https://folio.example.com/api/admin/manage/folders/3/sources/1/sync
```

## Storage

Two tables and one column (migration `20261224a0f001`): `FolderSources` (kind, settings, who added
it, the last sync's result), `SourceItems` (per listed file: its path, the Folio file it became,
its change token, a missed-sync count and its last error) and `Files.source_id`. Deleting the
folder deletes its sources. Backups include both tables; a folder export does not carry its
sources, and imported files are plain files.
