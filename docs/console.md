# The console

[繁體中文](console.zh-TW.md)

The **Retrieval Terminal** console is a React SPA served at `/admin`.

## Console login

You sign in by pasting an **access token issued for this service** — usually an MCP Gate personal access token (PAT), or an access token from your OIDC provider — or an [API key](auth.md#api-keys). The server verifies it once, offline, exactly like a REST or MCP call (signature, issuer, audience, expiry; it must carry a `sub` and a `jti`), then sets an HttpOnly session cookie. The token itself is never stored or sent back.

- **The session is you.** You see and manage exactly the folders owned by the user the token was issued to (folders are keyed on its `sub`) — the same folders every token of that user reaches over REST and MCP. Folders you create in the console belong to you too. Other users' folders are invisible.
- **Two tiers.** Any valid token can sign in and manage its own folders. Changing runtime **Settings**, testing arbitrary endpoints, and reading the settings **Audit Log** and server-wide storage figures need the **`rag:admin`** scope (or the admin role, when `auth.console.admin_claim` is set; an API key is always an admin — see [Admin rights from a role or a group](auth.md#admin-rights-from-a-role-or-a-group)). Without it, Settings and System Health are read-only (secrets are always masked), and Overview / Index Jobs / Query Analytics always cover only your own folders — `rag:admin` unlocks global settings, never another user's folders, jobs or queries. Admins also see on the Overview how many folders still belong to a pre-1.4.1 per-token key (see [Folder ownership](auth.md#folder-ownership)).
- **Sessions** last `auth.console.session_hours` (8 h) or until the token expires, whichever is first. With the [revocation feed](auth.md#token-revocation) enabled, revoking the token in MCP Gate also ends its sessions within a poll interval; without it a running session lasts until expiry or *Sign out* (verification is offline).

**Issuing tokens in MCP Gate.** No MCP Gate change is needed:

1. *Services* → open the Folio service → *Scopes declared by this server* → add **`rag:admin`**. Do **not** mark it as a default scope (defaults are preselected on every new token). If the service restricts its *Allowed scopes*, allow `rag:admin` too.
2. *Issue Token* → *Target service*: Folio (audience = `auth.audience`). Tick `rag:admin` for operators who may change settings; leave it off for people who only manage their own folders. Give it a label and copy the token — it is shown once.

Paste the token on the login screen. Folders created before 1.4.1 belong to the token that created them until that token is used again, which moves them to you (see [Folder ownership](auth.md#folder-ownership)). Scripts can skip the cookie and call `/api/admin/*` with `Authorization: Bearer <token>` — the same rules apply, and no CSRF header is needed.

**Dev mode.** With `auth.enabled: false` there is no login: the console is open to anyone who can reach the port, with full admin rights and every folder visible (folders created there are owned by `console`). The server logs a warning at startup. Use it only on a trusted machine.

**Network exposure.** Even with login on, keep the console (`/admin`, `/api/admin/*`) reachable only from trusted networks — a VPN, an internal network, or a reverse proxy that restricts it — and serve it over HTTPS. Login protects folders and settings from people without a valid token, but the console can upload and delete documents, run queries against your model endpoints and (with `rag:admin`) change them, so it should not face the open internet. `/mcp` and `/api/rag/*` are designed to be reachable by MCP clients and need only a valid token.

| Page | What you do there |
|------|-------------------|
| **Overview** | The live retrieval pipeline, corpus readouts, index health, and model-service status. |
| **Library** | Every document of all your folders in one table, paginated on the server (sort by name, upload date or size). A **filter rail** narrows it: tags with document counts (click to toggle; *any* or *all*), folders, file type, upload date range, part of the name, and metadata conditions (key, operator — `=`, *one of*, `≥`, `≤`, *is set*, *is not set* — and value). Active filters show as chips above the table (click one to remove it), and the whole view lives in the URL, so it can be bookmarked or shared. Type in **search inside documents** to rank the same filtered documents by content instead (their best passage, hits and score, the top 50); clear it to get the list back. **Select** rows (across pages) to add or remove tags or set or clear a metadata key on all of them at once, with progress and a per-document error list. **Click a row** for its panel: folder (a link to it), type, size, index status, dates, editable tags, metadata and description, a download, a search inside just that document, and **Chunks** (the [chunk view](#the-chunk-view)). On a phone the rail opens from a *Filters* button. See [below](#the-library). |
| **Folders** | Create folders (owned by you); open one to upload files (with tags), give a file tags and metadata (the tag button on its row), watch per-file index status, view chunks next to the document they came from ([chunk view](#the-chunk-view); the AI context line is shown apart from the document text), reindex, or delete. **Export** downloads a folder as one archive and **Import** brings one back as a new folder of yours ([details](backup.md#in-the-console)). Files indexed by an older chunking pipeline, or with another embedding model than the configured one, show **Re-index recommended**; the folder list counts them per folder (**N stale**) with a one-click re-index. |
| **Search Playground** | Run a live query against a folder and see the **per-signal retrieval trace** — Vector · BM25 · Hybrid · Rerank ranks side by side — plus an optional RAG answer, which you can rate with a thumbs up or down ([answer ratings](#answer-ratings)). A citation of a PDF opens the PDF at the passage ([PDF citations](#pdf-citations)). **Filters** opens the Library's tag, metadata and (with All folders) folder filters; they apply to every search on the page. Pick **All folders** to search every folder at once (each hit shows its folder; folders that were not searched are listed with the reason), and switch **Passages / Documents** to see ranked documents with their best passages instead. The answer and the trace need one folder and passages. |
| **Index Jobs** | Live stream of indexing jobs with progress; cancel a running job. |
| **Query Analytics** | Volume, latency, zero-result rate, top queries and knowledge gaps, and the [answer ratings](#answer-ratings) given on the Search page. |
| **Evaluation** | Auto-generate a question set and score `production` (same call as `/api/rag/query`), `vector`-only and `bm25`-only on Recall@k · MRR · nDCG@k; baseline deltas only against runs on the same question set. |
| **Settings** | Live, persisted configuration in four tabs: **Models** (every model connection, with a Test button each), **Indexing**, **Retrieval** and **Speech** (switches and tuning), with retrieval presets. Changing anything needs `rag:admin`. See [below](#settings). |
| **System Health** | Live connectivity to every external dependency. |
| **Audit Log** | A timeline of every runtime settings change and who made it (`rag:admin`). |

## PDF citations

On the Search page, a citation `[n]` in an answer opens the PDF behind result card *n* when that source is a PDF; for other file types it scrolls to the card, as before. Each PDF result also shows its page as a chip (`p.3`) that opens the PDF there: in the Passages results, in the trace, in the Documents view's passages, and in *Search inside this document* in a Library document's panel.

The viewer opens at the cited page and marks the passage on the page's text layer. It finds the passage by comparing letters and digits only, so line breaks, end-of-line hyphens, ligatures, full-width characters, spaces between Chinese characters and the Markdown marks of the chunk text do not matter. It looks on the page before the cited one, the page itself and the two after it, so a passage that runs over a page break is marked on both pages, and it opens at the first marked page. The bar under the title says what happened:

- **Passage marked on p.N** — at least 90 % of the passage's letters were found, in order.
- **Part of the passage is marked** — between 20 % and 90 % was found (for example a table, whose chunk text is written as `row, column = value`); the parts that were found are marked.
- **This page has no text layer** — a scanned page (read by the vision model when Folio indexed it). The PDF opens at the page without a mark.
- **The passage was not found on the text layer** — the PDF opens at the cited page without a mark.

Use the arrows (or ← / →) to change page, − / + to zoom (the percentage resets to the panel width) and Esc or the close button to close. On a phone the viewer fills the screen.

The PDF is fetched from `GET /api/admin/manage/folders/{id}/files/{file_id}/download`, the same route as the download button, so only your own files open. The viewer and pdf.js are loaded the first time a viewer opens; the console's first load does not grow by more than a few kilobytes.

## Settings

Edits from every tab collect in one bar at the bottom and take effect when you **Apply** them (**Review** lists each change with an undo). Each setting has one sentence under its name; an **(i)** next to the name holds the details.

- **Models** holds every model connection and nothing else, as one card per model: Embedding, LLM, Contextual-prefix LLM, Reranker, Vision model and Speech-to-text. A card shows the model's status (*set*, *not set*, *inherits LLM* or *off*; *set* means the values are filled in, not that the endpoint answers — after **Test** the card says *reachable* or *unreachable*, until the next apply), its full model name, provider and endpoint, where its key comes from, and **Test**. **Edit** opens the card's fields — provider, model, endpoint, key, timeouts, retries and templates — inside it; a card with unapplied changes is marked and stays open. The embedding card holds the re-index warning.
- **Indexing**, **Retrieval** and **Speech** hold the switches and tuning: PDF parsing mode and page limits, contextual retrieval, the retrieval knobs, the reranker's on/off and thresholds, [query rewriting](how-it-works.md#query-rewriting) (on/off, technique, the weak-search threshold; the Search Playground's trace then shows whether it fired and the queries it searched), and transcription. A switch that is on while its model is not set (reranker on without a rerank model, PDF parsing `vision` without a vision model, transcription on without an endpoint) shows **Needs a model →**, a link to that model on the Models tab.
- These three tabs start with the **pipeline strip**: upload → parse → chunk → context → embed → search → rerank → answer. Click a stage to open its settings. A stage that is switched off (contextual retrieval, the reranker) drops out and the items hop over it; PDFs without a vision model take the text layer; audio shows whether it is transcribed or refused. The strip follows unapplied edits, so you see the effect before you apply.
- Top K, similarity cutoff, the reranker threshold, auto-merging, neighbour expansion, hybrid fusion, contextual retrieval and PDF parsing each have a small diagram of their effect on sample data, with a one-line caption, following the value in the form.
- With *reduce motion* set in the operating system, nothing moves: the strip and the diagrams show their end state.

Old links of the form `/settings/<section>` (for example `/settings/reranker`) still open the tab that holds that section's switches.

## Answer ratings

Under an answer on the Search page, **Was this answer helpful?** has a thumbs up and a thumbs down. A thumbs down is saved at once and then asks what was wrong: *Wrong answer*, *Missing information*, *Wrong citation* or *Other*, plus an optional sentence. **Skip** or the close button keeps the thumbs down without a reason. Clicking the other thumb changes the rating of that answer; it never adds a second one.

A rating keeps the question, the answer text and the chunks behind its `[n]` citations as you saw them, who rated it and when. Ratings stay until their folder is deleted (they are not pruned with the query logs), are in a full [backup](backup.md), and are not part of a folder export: the export carries the folder's content, and its ratings belong to the people of this Folio.

**Query Analytics** shows, for the folders and window selected: the ups and downs next to each top query, the thumbs-down reasons, the rated questions with their counts and reasons, and the latest thumbs-down with their comments.

API: the answer comes with an `answer_id` (on `POST …/query` with `answer: true`, and on the `done` frame of `…/query/stream`); `PUT /api/admin/manage/folders/{id}/answers/{answer_id}/feedback` with `{question, answer, citations: [{n, node_id, file_name}], rating: 1 | -1, reason, comment}` stores or changes the rating (`reason` and `comment` only with `-1`; another person's folder is 404). `GET /api/admin/analytics` returns them under `feedback`.

## The Library

The sidebar's **Library** (`/admin/library`) lists documents; **Folders** (`/admin/folders`, with the
*Index Jobs* tab) is where you create folders and upload. Old links to `/folders` and `/jobs` keep
working, and `/folders?folder=<id>` opens one folder.

- **Filters are one AND condition**, the same [document filter](api.md#document-filters) as the API:
  a document must match every chip. Several tags match *any* of them by default; switch to *all* in
  the Tags header. Rows on one metadata key combine (`year ≥ 2020` and `year ≤ 2024` is a range). A
  metadata value is typed like in the edit box: `2024` is a number, `"2024"` text, `true` a boolean,
  `2024-03-01` a date. The *to* date is inclusive.
- **The URL** holds every filter, the content query, the sort and the page, for example
  `/admin/library?tag=invoice&m=year:gte:2024&sort=name&order=asc`.
- **Bulk edits** write one `PATCH` per document that changes (a document that already has the tag or
  value is left alone), two at a time; a failure is listed by document and the rest still go through.
  Tag counts and metadata keys refresh afterwards.
- **Search inside this document** runs the folder's search with `filters.file_ids` set to that one
  document.

## The chunk view

A file's eye button in **Folders** (or **Chunks** in a Library document's panel) opens its chunks
next to the document they came from.

- **Left: the document as Folio read it** — the text every chunk was cut from, with its headings,
  page marks (PDFs, xlsx sheets) and tables. Tables are drawn from their stored structure: rows,
  columns, merged cells and header rows.
- **Right: the chunks**, in order, each with its page, heading path and AI context line.
- **Select a chunk** and the document scrolls to its passage and highlights it (for a table, its rows).
  **Click or select text in the document** and the bar on top names the chunk(s) that hold it.
- **A table split over several chunks** shows, in each chunk, the header row and that chunk's rows,
  marked *Table · part 2 of 7*. Every data row is in exactly one part.
- **Large documents** come in parts of about 200,000 characters; *Earlier part* / *Later part* move
  through them, and selecting a chunk loads the part that holds it.
- **On a phone** the document and the chunks are two tabs; picking a chunk shows its passage.

Indexing stores the parsed document with each chunk's span. A chunk whose passage cannot be found
exactly is marked *page only* rather than given a guessed place. **Files indexed before Folio 1.7**
have no stored document: the view says so, lists their pages (when the format has pages) with the
chunks on each, and offers **Re-index this file**, which gives exact passages. Search and the chunk
list work the same for those files either way.

### Editing a chunk

The pencil on a chunk opens it for editing: its **context** (the line search reads with the chunk;
for a generated one, the *AI context*) and its **text**. **Save** writes both into the chunk's own row
and, in the same transaction, its new embedding and keyword entry, so search finds the new text at
once and no longer matches the old one. Cached search results of the folder are dropped.

- The chunk is embedded the way indexing embeds it: context, file name and heading path, then the
  text, with the embedding model the file was indexed with. If another model is configured now, the
  edit is refused (`embedding_model_changed`): re-index the file first. A context that does not fit
  the model's input window with the text is shortened, as indexing does, and the view says so.
- An edited chunk is marked **edited** (who and when). It keeps its passage on the left: the
  document is not changed, so the left side still shows what the chunk was made from.
- The larger block that auto-merging may return instead of the chunk is rebuilt from its chunks, so
  it holds the new text too.
- A table chunk can be edited like any other; its text changes, the table drawn on the left does not.
- An empty text is refused. Edits are not versioned: saving again replaces the previous edit.

**Re-indexing replaces edits.** A re-index rebuilds a file's chunks from its document, so an edited
chunk gets the document's text and a generated context back. Before every re-index it starts
(a file's re-index button, *Reindex selected*, *Reindex Folder*, the stale-files re-index), the
console counts the edited chunks it would replace and asks first; once you confirm, the re-index
leaves no note on the file. A re-index nobody confirmed (a changed upload, a pipeline or model
change, a REST or MCP call without `edits_confirmed`) that replaced edited chunks says so in the
file's warning (*Re-indexing replaced N edited chunk(s); their edits are gone*), so the file shows
**Partial**. *Reindex Folder* clears the folder's index first, so its lost edits are not counted and
it leaves no note either way.

API: `PATCH /api/admin/manage/folders/{id}/files/{file_id}/chunks/{node_id}` with
`{"text": "…", "context": "…"}` (the `node_id` comes from the `/view` endpoint);
`GET /api/admin/manage/folders/{id}/edited-chunks` returns the edited chunks per file. To say a
re-index may replace edits without the note, send `"edits_confirmed": true` in the body of
`POST /api/admin/manage/folders/{id}/files/{file_id}/retry` and `POST /api/admin/manage/folders/{id}/retry`,
or `edits_confirmed=true` with `force=true` on `POST /api/rag/file/{file_id}/index`. It defaults to `false`.

## Folder sources

A folder's page has a **Sources** panel for the directories the folder syncs from: each source's
path, how many files it made, its last sync and what it did, **Sync now** and **Remove**. Admins add
a directory there (under the roots in `rag.sources.directory_roots`). See
[Folder sources](sources.md#in-the-console).

## Re-indexing after an upgrade

Chunking changes are versioned per file. A file indexed by an older pipeline keeps working exactly as before, but shows **Re-index recommended** in the folder view (and `reindex_recommended: true` in `GET /api/rag/file/{id}/index/status`). Use the row's re-index button, or the header link that selects all such files, then *Reindex selected*. Per-file re-indexing is incremental from then on; *Reindex Folder* drops the folder's table and rebuilds everything.

You don't have to open every folder to find them: the folder list shows an amber **N stale** badge on each folder that holds such files (`reindex_recommended_files` in `GET /api/admin/folders`), and the re-index button in that folder's row re-indexes just those files.

The current pipeline is version 3 (section-aligned chunks, with the version-3 context prompt), so every file indexed before it is marked. Until it is re-indexed, a file keeps its old chunks and is still searchable.

## Re-indexing after changing the embedding model

Each file also records the embedding model and dimension it was indexed with (`embedding_model`, `embedding_dimension`). When `rag.embedding.model` or `rag.embedding.dimension` changes — in `config/models.yaml` or on the Settings page — every file indexed with the old one is marked **Re-index recommended** the same way, at once, and counts towards the folder's **N stale** badge: its vectors came from the other model and do not match new queries. The badge's tooltip and the API's `reindex_reason` say which case it is (`embedding` or `pipeline`). Switching back to the old model clears the mark. Files indexed before 1.4.2 have their dimension filled in from the folder's vector table when the server starts; a file whose model or dimension was never recorded is not flagged for it.
