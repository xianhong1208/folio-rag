# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Folder sources: sync a folder from a server directory (#21, #22, part 1).** A folder can follow a directory on the server. A sync (a background job of kind `sync`) adds new files, replaces the content of changed files in place (same file id, tags, metadata and description; only files whose modification time or size moved are read, and their SHA-256 decides), removes files gone from the directory after a complete listing, and indexes the added and changed files in the same job with the incremental path. A sync never deletes or rewrites a file it did not create: every file a source adds carries `Files.source_id`, every replace and removal checks it, and a source file named like an existing file (an upload, another source's file) is reported as a conflict and left alone. A sync that would remove more than half of the source's files stops before changing anything and waits for confirmation (`confirm_removal`). The directories a source may read are listed in the new `rag.sources.directory_roots` (empty = off; config file only); only `rag:admin` can add a directory source; paths with `..`, symlinks out of the root, FIFOs and devices are refused or skipped, and the upload size and type limits apply. A folder's page gets a **Sources** panel (add a directory, Sync now, last run with counts and conflicts, remove); REST: `/api/admin/manage/folders/{id}/sources*` and `/api/admin/manage/source-roots`. Removing a source keeps its files as ordinary files. Edited chunks of a file changed at the source are replaced, with the usual note. Migration `20261224a0f001` adds the tables `FolderSources` and `SourceItems` and the nullable column `Files.source_id`; existing rows do not change. No scheduler yet: syncs run on Sync now. See [Folder sources](docs/sources.md).
- **Run without MCP Gate: any OIDC issuer, and API keys (#106).** `auth.issuer` may now be any OAuth 2.1 / OIDC provider whose access tokens are JWTs (Keycloak, Entra ID, Auth0, Authentik, ...), not only MCP Gate. Folio finds the signing keys through OIDC discovery (`{issuer}/.well-known/openid-configuration` -> `jwks_uri`) and falls back to `{issuer}/.well-known/jwks.json` when there is none, so MCP Gate setups need no change. New `auth.algorithms` (default `[RS256, ES256]`; asymmetric only, `none` and HS* stop the start). New `auth.console.admin_claim` / `admin_values` give admin rights from a role or group claim (for example Keycloak's `realm_access.roles` containing `folio-admin`) next to the `rag:admin` scope; off by default. New `FOLIO_API_KEYS` (environment only): named keys, `<name>:<key>` separated by commas, each an admin, usable as a bearer token on `/mcp` and the REST API and on the console's sign-in page; folders a key creates belong to `key:<name>` (stored under `storage/key_<name>/`) and are apart from every person's folders. Keys work next to an issuer, or alone with `MCP_GATE_URL=` empty; they are compared in constant time and never logged (logs show `key:<name>`). Replacing or removing a key ends the console sessions signed in with it. No migration: existing `sub:<sub>` owners are unchanged. In `docker-compose.yml` an empty `MCP_GATE_URL` now stays empty instead of falling back to `http://localhost:4568`. See [Ways to sign in](docs/auth.md#ways-to-sign-in), with a Keycloak walk-through.
- **Figures are described by the vision model (#18).** With `rag.parsing.vision` configured, a figure (chart, diagram, table image, photo) is indexed as its own passage `[Figure: …]`: 1-3 sentences with its title, axis labels, legend and the numbers it shows, in the document's language, with content type `picture` (FIGURE in the console) and its page, so it is found and cited like any passage. Pages read by the vision model describe their figures in the same call (a new line in the page prompt). Images embedded in Office / OpenDocument files and in PDFs read from their text layer (`rag.parsing.pdf: text`) get one vision call each; images under 64 px a side or 150 × 150 px, or drawn on less than 3 % of the page (logos, icons, rules), are skipped and a repeated image is described once. Each described figure counts as one page against `max_pages_per_file` and `max_pages_per_day`; the new setting `rag.parsing.max_figures_per_file` (default 50; Settings → Indexing) caps them per file. A figure over a cap, or one the model fails on, gets no description, the file still indexes, and its warning says how many were left out. Without a vision model nothing changes. On the 26-question figure set (`evals/rag/figures/`), the answer was in a passage of the right file for 0/26 questions without descriptions and 26/26 with them (3 runs, no spread; 1 call and about 1 s per document). No migration: files indexed before get descriptions when they are re-indexed. See [How Folio works](docs/how-it-works.md#features-in-detail).

### Changed
- `src/fastmcp_tools/mcp_gate_hooks.py` is MCP Gate's file at v1.7.2: with `auth.tool_policy` on, an approved tool whose schema uses `$ref` is no longer hidden or refused (MCP Gate #109). Folio's own tools have no `$ref`, so nothing changes for them.
- The READMEs say that MCP Gate is optional, with a *Sign-in options* table: no sign-in, MCP Gate, and what another OAuth server cannot do yet (#105).

### Fixed
- Settings → Models: a card with its model filled in said *ready* without anyone calling the endpoint, so a speech-to-text server that no longer served the model still looked fine. The word is now *set*; after **Test** the card says *reachable* or *unreachable* (#103).
- A PDF page that is mostly one image (read from the text layer) now gets its "most of this page is an image" marker: the image's position came from a pypdfium2 call that version 5 removed, so the share was always 0.
- **Tool call reports and quotas from MCP Gate 1.7 (#98).** With `auth.tool_policy` on, Folio reports every `/mcp` tool call to MCP Gate (tool, token id, outcome, duration; no arguments or results) and enforces the quotas set for the Folio service. Folder tools are reported and limited as `Folio.folder`, so no folder name reaches MCP Gate and a quota on `Folio.folder` covers every folder tool. An MCP Gate older than 1.7 does not take reports: Folio logs that once and calls go on. `src/fastmcp_tools/mcp_gate_hooks.py` is now MCP Gate's file at dev e849cb3, unchanged. No configuration change. See [Tool approvals and access rules](docs/auth.md#tool-approvals-and-access-rules).

## [1.8.0] — 2026-12-24

### Added
- **Query rewriting when the first search is weak (#17).** New Retrieval settings `rag.retrieval.query_rewrite.enabled` (default off), `technique` (`translate` or `rewrite`), `threshold` (default 0.95) and `timeout`. When the first search's best rerank score is below the threshold, the LLM writes one more query (`translate`: the question in the other language, results merged by score; `rewrite`: a clearer wording, the better list kept) and Folio searches again; clear questions make no LLM call. An LLM timeout or error returns the first results and logs a warning. The `Folio_<folder>` MCP tool takes an optional `rewrite` argument (true/false) that overrides the setting per call, and the response carries a `rewrite` object while rewriting is on; with it off the response is unchanged. The tool's input schema gained a parameter, so a tool pinned in MCP Gate needs approving again. The console's retrieval trace shows whether the weak branch fired and the queries searched. A new hard set (`evals/rag/golden_qa_hard.yaml`, 59 reworded golden questions; `scripts/eval_retrieval.py --set hard`) and `scripts/eval_query_rewrite.py` measure it: `translate` raised the hard set's R@5 from 0.915 to 0.966 and the golden set's from 0.976 to 0.981 (3 runs, no spread), adding about 1.5 s to a search that fires (3 of 205 golden and 3 of 59 hard questions did). Multi-query, HyDE and a fused rewrite were measured and dropped. No migration. See [Query rewriting](docs/how-it-works.md#query-rewriting).
- **Rate answers (#20).** An answer on the console's Search page has a thumbs up and a thumbs down. A thumbs down asks what was wrong (wrong answer, missing information, wrong citation, other) and takes an optional sentence; closing the question keeps the thumbs down without a reason. Rating the same answer again changes its rating. Query Analytics shows the ups and downs next to the top queries, the thumbs-down reasons, the rated questions and the latest thumbs-down with their comments, for your own folders only. Answers now carry an `answer_id` (`POST /api/admin/manage/folders/{id}/query` with `answer: true`, and the `done` frame of `…/query/stream`); new endpoint `PUT /api/admin/manage/folders/{id}/answers/{answer_id}/feedback`; `GET /api/admin/analytics` adds `feedback`. See [Answer ratings](docs/console.md#answer-ratings).
- **Citations open the PDF (#19).** On the console's Search page, a citation `[n]` of a PDF, and the page chip (`p.3`) of a PDF result, open the PDF inside the console at the cited page with the passage marked on the page's text layer. The same chip opens the PDF from a document's matching passages (Documents view) and from *Search inside this document* in a Library document's panel. A passage that only partly matches the text layer is marked where it matches (the viewer says how much); a page without a text layer (a scanned page) opens without a mark and says so. Other file types keep the old behaviour (`[n]` scrolls to the result card). The viewer uses pdf.js (`pdfjs-dist`, Apache-2.0): it is a separate chunk, fetched the first time a viewer opens, and its worker, CMaps and image decoders ship with the console build (no CDN). The PDF comes from the existing download route, so another person's file is still 404. The retrieval trace's results now carry `metadata.mcp_file_id` like the other result shapes. See [PDF citations](docs/console.md#pdf-citations).

### Changed
- **Settings, easier to follow (#93).** The **Models** tab now holds every model connection and nothing else, as one card per model (embedding, LLM, contextual-prefix LLM, reranker, vision, speech-to-text): status, full model name, endpoint, key source and Test, with **Edit** opening the model's fields inside the card; the separate role cards are gone. **Indexing**, **Retrieval** and **Speech** hold only switches and tuning, and start with a pipeline strip (upload → parse → chunk → context → embed → search → rerank → answer): click a stage to open its settings; a stage that is switched off drops out and the items hop over it, following unapplied edits too. Top K, similarity cutoff, reranker threshold, auto-merging, neighbour expansion, hybrid fusion, contextual retrieval and PDF parsing each show a small diagram of their effect. Every setting has one sentence; the details moved into an (i) tooltip. A switch that is on without its model shows a *Needs a model →* link to it. Nothing moves when the system asks for reduced motion. Old `/settings/<section>` links still work. See [Settings](docs/console.md#settings). No API or configuration change.

### Upgrade notes
- Migration `20261223a0f001` creates the table `AnswerFeedback` (one row per rated answer: folder, question, answer, cited chunks, rating, reason, comment, who, when). No existing table or row changes. Ratings are deleted with their folder, kept out of the query-log retention, included in full backups and left out of folder exports.

## [1.7.0] — 2026-12-23

### Security
- pypdf advisory CVE-2026-150312 (memory use from crafted CMap entries) is accepted in `.github/pip-audit-ignore.txt`: Folio reads every PDF with the vision model or the pypdfium2 text layer, never with pypdf, and llama-index-readers-file still requires pypdf below 7.

### Added
- **Side-by-side chunk view (#84).** The console's chunk viewer (a file's eye button in Folders, and **Chunks** in a Library document's panel) shows the document as Folio read it on the left and the file's chunks on the right. Selecting a chunk scrolls the document to its passage and highlights it; clicking or selecting text in the document lists the chunk(s) that hold it. Tables are drawn as tables on both sides from their stored structure (rows, columns, merged cells, header rows), not rebuilt from the chunk text; a table split over several chunks shows each chunk's rows, marked "part 2 of 7". On a phone the two sides are tabs. New endpoint `GET /api/admin/folders/{id}/files/{file_id}/view?start=` (console session, owner-checked like the chunk list); the document comes in windows of about 200,000 characters.
- Indexing keeps, next to each stored file, `<file id>.view.json.gz`: the parsed document, each table's structure and each chunk's character span in it. A span is kept only when the passage, whitespace and heading lines aside, equals the chunk text; a chunk that cannot be placed is shown by page. No database migration; chunk rows and search are unchanged. Backups carry the file (it is under `storage/`), deleting a file or folder removes it, and a folder export ships it as `files/<file id>.view.json.gz` (an older Folio importing the archive ignores it).

- **Edit a chunk (#86).** In the chunk view, the pencil on a chunk edits its text and its context line. Saving writes them into the chunk's row together with a new embedding (made by the model the file was indexed with; refused with `embedding_model_changed` when another one is configured) and a new keyword entry, so search finds the new text at once; the folder's cached search results are dropped, and the parent block that auto-merging returns is rebuilt from its chunks. The chunk is marked edited (who, when). Re-indexing rebuilds chunks from the document and replaces edits: the console counts them and asks before every re-index, and a confirmed re-index leaves no note. A re-index nobody confirmed (a changed upload, a pipeline or model change, a REST or MCP call without `edits_confirmed`) that replaced edited chunks says so in the file's warning. The console's retry endpoints take `"edits_confirmed": true` in the body, `POST /api/rag/file/{file_id}/index` takes `edits_confirmed=true` (default `false`). New endpoints `PATCH /api/admin/manage/folders/{id}/files/{file_id}/chunks/{node_id}` and `GET /api/admin/manage/folders/{id}/edited-chunks`. No migration: the edit marks live in the chunk's metadata.

### Upgrade notes
- Files indexed before this version have no view file: the chunk viewer says so, maps their chunks to pages only, and offers **Re-index this file**. Their search and chunk list work as before; re-indexing is incremental and reuses the stored prefixes and embeddings.

## [1.6.1] — 2026-12-22

### Security
- **filelock 4.3.0** (from 4.2.8) for its December advisories. Two advisories stay accepted in `.github/pip-audit-ignore.txt`, each with its reason: transformers' `serve` command model pin (Folio never runs `transformers serve`; the fix needs huggingface-hub 2.x) and pillow's ImageMath divide crash (no fixed release; Folio never calls ImageMath).

### Added
- **MCP Gate tool approvals and access rules on `/mcp` (opt-in; MCP Gate 1.6, its #37).** With `auth.tool_policy.enabled` (`FOLIO_TOOL_POLICY_ENABLED`, default `false`) Folio runs MCP Gate's own middleware (`examples/mcp_gate_hooks.py` from MCP Gate dev `62bf227`, vendored unchanged as `src/fastmcp_tools/mcp_gate_hooks.py`, checked against MCP Gate's golden vectors): only tool definitions approved in the MCP Gate console are listed and callable, the Folio service's access rules (deny / only these tools, per token, client, user or group) apply to each token, and a call that only lacks a scope gets HTTP 403 `insufficient_scope` (step-up). The policy is read every `poll_interval_sec` (15) with the revocation feed's resource-server client and cached in `storage/.mcp_gate_policy.json` (mode 600); before any policy arrives every tool is hidden (`fail_mode: closed`, or `open`). Every per-folder tool is pinned and ruled as one tool, `Folio.folder` (the folder tool without the folder), and other tools by their definition before the caller's own text is added, so one approval covers every folder and no folder name or note reaches MCP Gate. `/health/detailed` shows `checks.tool_policy` when it is on. Off, nothing changes. See [Tool approvals and access rules](docs/auth.md#tool-approvals-and-access-rules).

### Fixed
- **Folder descriptions are now added per caller.** People with a folder of the same name share one MCP tool (`Folio_<folder>`); its registered description no longer includes a folder description, and each caller's tools/list adds only that caller's own description of the folder (as before: `Folder purpose: …` under the title and `Folder notes: …` at the end). A changed or cleared description shows in the next tools/list instead of after the 60-second list cache. The definition MCP Gate pins (`Folio.folder`) is unchanged, so no new approval is needed.

## [1.6.0] — 2026-11-20

### Added
- **Tags and metadata on documents, and filters by them (#12, first part of 1.6).** A file now carries flat key/value **metadata** next to its **tags**: keys `[a-z0-9_]{1,40}` (at most 32), values a string (≤ 500 characters), a number, a boolean or a `YYYY-MM-DD` date; nested values are refused with 422. Tags are trimmed, at most 64 characters and 32 per file, de-duplicated and matched case-insensitively, one namespace per person across all folders. Set them on upload (`tags` comma-separated, `metadata` a JSON object, REST and console) or with `PATCH /api/folders/{id}/files/{file_id}` (now also `metadata`; console: `PATCH /api/admin/manage/folders/{id}/files/{file_id}`); an edit drops the folder's cached search results. Migration `20261119f0b001` adds `Files.metadata` (`'{}'` for existing rows) and GIN indexes on `Files.tags` and `Files.metadata`; existing tag values are not rewritten.
- **A document filter** — one flat AND object: `tags_any`, `tags_all`, `folders`, `file_type`, `uploaded_after`, `uploaded_before`, `name_contains`, and `metadata` conditions (a value, `in`, `gte`, `lte`, `exists`). Unknown fields and operators are a 422 that names them. Folio builds the SQL itself with bound parameters (never llama-index `MetadataFilters`, which pastes values into SQL) and always adds the caller's owner scope. See [Document filters](docs/api.md#document-filters).
- **Filtered search in one folder:** `POST /api/rag/query` and the console's playground API (`POST /api/admin/manage/folders/{id}/query`, its trace and `/query/stream`) take `filters` (the Search page has no filter controls yet: that comes with the Library page). The matching files restrict both the dense and the BM25 query; a filtered dense query turns on pgvector's iterative HNSW scan (`hnsw.iterative_scan = relaxed_order`), so a selective filter still returns `top_k` hits. No matching document returns an empty result. The result cache key includes the filter.
- **`POST /api/documents/search`**: your documents across all your folders, filtered, sorted (`name`, `uploaded`, `size`) and paginated (`limit` ≤ 200, `offset`), each with its folder, index status, tags, metadata and description. **`GET /api/tags`** (tags with document counts) and **`GET /api/metadata/keys`** (keys, value types and counts). Bearer token or console session.
- The console's file table shows each file's tags and how many metadata keys it has, a tag button edits a file's tags and metadata, and an upload asks for tags.
- **Search across folders and results by document (#13, #14, second part of 1.6): `POST /api/search`.** One search over all your folders (or the `folders` you name), with an optional `filters`, answered as passages (`group_by: passage`) or documents (`group_by: document`). Each folder is searched in parallel with its own index and keyword segmenter (four at a time, inside the query limit; the query is embedded once and segmented once per segmenter); the candidates are pooled and reranked once (at most 150), or merged by reciprocal rank when there is no reranker or the rerank fails — raw similarity scores are never compared across folders. Documents are ranked by their best passage (MaxP), ties by the number of matching passages, each with up to 3 snippets; names, tags and metadata are read live, so a renamed folder or file shows at once. Folders that cannot be searched are listed in `skipped_folders`: nothing indexed, files indexed with another embedding model or dimension, over `rag.retrieval.max_search_folders` (new, default 20, live), or a failed search. Results are cached per query, folders, filter matches, `group_by` and settings, and any change in one of the searched folders drops the entry. One folder with passages runs the existing single-folder search. See [Search across folders](docs/api.md#search-across-folders).
- The console's Search page has **All folders** in its folder list (the first folder stays the default) and a **Passages / Documents** switch; across folders each hit names its folder, and skipped folders are listed with the reason. The answer and the trace still need one folder and passages.
- **MCP: `folio_find`, find documents across all your folders (#16, third part of 1.6).** One person-wide tool (not one per folder; every caller sees it): `folio_find(query?, filters?, folders?, limit?, offset?)`. With a `query` it is the search across folders by document — documents ranked by their best passage with up to 2 short snippets, `hits`, `score` and `skipped_folders`; without one it lists the documents matching `filters`, newest first, with `total` / `next_offset` (and, when called with no argument, your top tags and metadata keys as `vocabulary`). Each document names the folder tool to search it with (`tool`). The scope is the token's person (`sub`), never an argument; a token without `sub` is refused, a `sub` that owns nothing gets an empty answer, and open mode covers every folder like REST. Bad filters are refused with the key's name, a folder that is not yours is `folder_not_found`, and the answer is cut to `rag.retrieval.mcp_response_token_budget`. In tools/list its description carries the caller's own top tags and metadata keys. See [MCP tools](docs/api.md#mcp-tools).
- **MCP: the folder tools' `search` mode takes `file_ids` and `filters`** to search only some documents of the folder (ids from `folio_find` or `list`; the same document filter). The ids restrict both the dense and the keyword query; ids of other folders are ignored and listed in `scope.ignored_file_ids`, and a call where none is left is refused. A filter that matches nothing searches nothing.
- `folio_mcp_tool_calls_total` and `folio_mcp_tool_call_duration_seconds` have the modes `find` and `find_list`.
- **The console's Library page (#15, last part of 1.6).** `/admin/library` lists every document of all your folders in one server-paginated table (sort by name, upload date or size; 25–200 per page) with a filter rail: tags with counts (any / all), folders, file type, upload dates, part of the name and metadata conditions (`=`, one of, `≥`, `≤`, is set, is not set). Active filters show as removable chips, and the whole view (filters, content query, sort, page) is kept in the URL. A content search box ranks the same filtered documents by their best passage (`POST /api/search`, `group_by: document`) with hits, score and the best snippet. Selected rows (across pages) can get tags added or removed and a metadata key set or cleared in bulk, one `PATCH` per document that changes, with progress and per-document errors. A row opens a document panel: folder link, type, size, status, dates, editable tags / metadata / description, download, and a search inside that document. On a phone the rail is a sheet behind a *Filters* button and the table shows one column of cards.
- The Search page has **Filters**: the Library's tags, metadata and (with All folders) folders filters, applied to every search on the page.
- The document filter takes **`file_ids`** (1–100 document ids), so a search can be limited to named documents over REST too; the console's "search inside this document" uses it.
- `/admin/folders?folder=<id>` opens that folder (the Library's document panel links to it), and the browser's Back returns to the folder list.
- The retrieval eval (`scripts/eval_retrieval.py`, harness v3) scores results by document (`POST /api/search`, `group_by: document`: document recall@1/3/5/10 and MRR@10 against each question's source files), and `--split N` spreads the corpus over N folders to measure the search across them.

### Changed
- MCP: a folder tool's `list` mode returns each file's `description`, `tags` and `metadata`.
- Folder export / import (`main.py export-folder`, the console) carries each file's `metadata`; values the rules refuse are left out of an import with a warning.
- An upload without tags stores `[]`, not JSON `null` (files uploaded before 1.6 have `null`, read as no tags). REST file responses return `tags: []` and `metadata: {}` for them.
- On a phone, a file row's action buttons wrap instead of being cut off at the table's edge.
- The console's sidebar: the group that held *Folders* and *Index Jobs* is now called **Folders**, and **Library** is the new documents page. `/folders` and `/jobs` are unchanged.

### Fixed
- Long unbreakable text (URLs) in search passages, snippets and answers wraps instead of running past a phone's screen edge.

## [1.5.1] — 2026-11-19

### Changed
- **Breaking for installs: one CPU install, no GPU dependency groups.** `uv sync --extra local` now installs everything the in-process models need, with the CPU build of torch (2.14.1+cpu on Linux x86_64 and aarch64, the CPU index's macOS arm64 wheel) from PyTorch's CPU index. The `cuda`, `rocm-r714` and `cpu` groups, the AMD and CUDA wheel indexes and `[tool.uv] conflicts` are removed. Since 1.5.0 the only in-process models are CKIP segmentation (on the CPU by default) and optional HuggingFace embeddings, so a CUDA install carried about 4–5 GB of NVIDIA libraries nothing used. The lock goes from 280 to 200 entries (74 packages fewer: every `nvidia-*`, `cuda-*`, `rocm*`, `amd-torch-device-*` and `triton`); no other package changes version. An old `uv sync --group cuda|rocm-r714|cpu` fails with "Group … is not defined": drop the flag ([Upgrading to 1.5.1](docs/migrate-1.5.md#upgrading-to-151)).
- **Breaking: `rag.retrieval.ckip_device` (`CKIP_DEVICE`) accepts only `cpu`.** `cuda`, `cuda:N` and `auto` stop the start with a message pointing at the upgrade guide, and any other value is refused too (it used to fall back to the CPU with a warning). The default was already `cpu`. `main.py` no longer sets `PYTORCH_CUDA_ALLOC_CONF`.

### Fixed
- **The `linux/arm64` Docker image could not be built, so 1.5.0 was not published to Docker Hub.** The AMD ROCm wheel index is not explicit (torch's ROCm runtime libraries live there), and uv takes a package from the first index that has it, so `jinja2`, `markupsafe`, `mpmath`, `networkx` and `sympy` were locked to that index for every install, the core one and the Docker image included. Its `markupsafe` has no arm64 wheel. The five packages keep their versions and now come from PyPI (the AMD index itself is gone with the GPU groups, below). A test fails if any package other than torch is locked to an index other than PyPI.

## [1.5.0] — 2026-11-19

### Added
- **A Docker image and a compose file (#6).** `Dockerfile` builds the lightweight image `tonyhuang1101/folio`: `rag.profile: cloud` (no torch, no GPU stack, no local models; embeddings, LLM, reranker, the vision model for PDFs and images and speech-to-text are OpenAI-compatible endpoints such as Forgeyard or vLLM), the jieba segmenter, a non-root user (uid 10001), the committed console, a health check, migrations on start, `/app/storage` as a volume and logs on the console only. Its `models.yaml` ([`docker/config/models.yaml`](docker/config/models.yaml)) reads every endpoint, model name and key from the environment. `docker-compose.yml` runs it with `pgvector/pgvector:pg16` (health check, named volumes) and, with the `mcp-gate` profile, MCP Gate 1.4.0 with its own data and secrets volumes, wired so the issuer and the audience match. CI's new **Docker image (build + smoke test)** job builds the image and runs `scripts/docker_smoke.sh`: the whole stack with a stub model server, health and migrations, 401 without a token and 200 on `/mcp` with a token issued by that MCP Gate, an upload that is indexed and found by a search, the data kept across a restart and recreated containers, and each piece of state missing on its own (the storage volume, the database volume, a changed `POSTGRES_PASSWORD`, MCP Gate's secrets volume) stopping startup with a clear message. `publish-image.yml` pushes `linux/amd64` + `linux/arm64` images tagged `X.Y.Z`, `X.Y` and `latest` on a `vX.Y.Z` tag that matches `pyproject.toml` (and ends green, pushing nothing, without the `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` secrets). `ffmpeg`, which audio transcription needs, is left out of the published image (`--build-arg INSTALL_FFMPEG=true` adds it).
- **A deploy guide (#8):** [`docs/deploy.md`](docs/deploy.md) (and zh-TW): the image and compose file, pointing the models at Forgeyard or vLLM, matching `auth.issuer` and the audience with MCP Gate (the exact-match rule), a reverse proxy with HTTPS (nginx and Caddy), backups of the database and `storage/` together, what happens when one piece is missing, scraping `/metrics` (#11) in Docker with `METRICS_TOKEN`, and upgrades. Linked from both READMEs.
- `auth.internal_url` (`MCP_GATE_INTERNAL_URL`): where Folio fetches MCP Gate's signing keys, discovery documents and revocation feed when the issuer address does not work from where it runs (in Docker Compose, `http://mcp-gate:4568`). Tokens are still checked against `auth.issuer`. Empty = the issuer, as before.
- `rag.retrieval.segmenter` reads `FOLIO_SEGMENTER` (empty = the profile's default, as before). `FOLIO_CONFIG_DIR` sets the default of `--config-dir`; `FOLIO_LOG_DIR` sets the log directory, and set but empty logs to the console only; `NO_COLOR` turns the console's colour codes off.
- CI checks that the committed `static/console` equals a fresh build of the console.
- **Startup refuses a database and a storage directory that do not belong together.** Folio's data is split between PostgreSQL and `storage/` (in Docker, the `folio-db` and `folio-storage` volumes), and each can go missing on its own. A database that lists files none of whose most recent 200 are in `storage/` (a storage volume not mounted, a wrong `FOLIO_STORAGE_ROOT`) now stops startup with a message saying so; so does a new, empty database next to a `storage/` that already holds uploads (a database volume not mounted, a wrong `DATABASE_URL`), checked **before** migrating it so that a restart refuses again. Some files missing is only a warning. Before, both cases started healthy and showed no folders, or could not re-index or download anything. See [When one piece is missing](docs/deploy.md#when-one-piece-is-missing).
- **Prometheus metrics at `GET /metrics`.** HTTP requests by route template, method and status with a latency histogram; the retrieval stages of every search (`embed`, `dense`, `segment`, `bm25`, `fuse`, `rerank`, `prefetch`, `merge`, `expand`, the same timings as the query trace) and the whole search; per-folder MCP tool calls by mode and outcome; index jobs submitted, started and finished by kind and status, with their duration, the jobs waiting or running now, and files by result; requests to model endpoints by role (`embedding`, `llm`, `contextual_llm`, `rerank`, `asr`, `vision`) and outcome, with their latency; the MCP Gate revocation feed (last success, consecutive failures, stale, tokens held); the shared database pools; the version and profile; process CPU and memory. No label carries a folder, file, user, token or query, and every label takes a fixed set of values (routes are templates). On by default (`metrics.enabled` in `config/system.yaml`), but only for this host: without `METRICS_TOKEN` only a direct loopback client may scrape (anyone else, or a request with a proxy forwarding header, gets `403`); set `METRICS_TOKEN` in `.env` to scrape from elsewhere with `Authorization: Bearer <token>`. Keep `/metrics` off the internet at the reverse proxy either way. New dependency: `prometheus-client` (pure Python, no dependencies of its own). See [docs/metrics.md](docs/metrics.md) for the list, a scrape config, example queries and alerts.
- **`main.py backup` and `main.py restore`.** One archive (`folio-backup-<UTC time>.tar`) holds a `pg_dump` of Folio's database — every table, each folder's `data_*` vector table with its vectors and indexes included — the files under `storage/`, and a manifest: Folio version, migration revision, embedding model and dimension (and whether the Settings page overrode them), segmenter, the models the indexed files were really made with, folders with file and chunk counts, and a SHA-256 for every entry. The dump is taken from one exported snapshot that the manifest is read from too; a backup is refused while an index job runs unless `--allow-running-jobs` (the jobs are then recorded and come back as interrupted, with Retry). `restore` verifies every entry first (names, regular files only, checksums, nothing missing), refuses an archive from a newer Folio or made with another embedding model or dimension unless `--allow-mismatch`, refuses a database with tables or a `storage/` with folders unless `--force` (tables dropped, `storage/` moved aside, never deleted), always refuses while other connections to the database are open, and restores in one transaction. Neither needs a superuser. `restore --check` verifies without changing anything. Needs `pg_dump` / `pg_restore` / `psql` (same major version as the server or newer; `database.backup.pg_bin_dir`); a `pg_dump` older than the server is refused up front, and client tools newer than the server (e.g. 18 against PostgreSQL 15, where `pg_restore` would fail on `SET transaction_timeout`) restore through `pg_restore --file=- | psql --single-transaction` without the opening `SET`s the server does not know. See [docs/backup.md](docs/backup.md).
- **`main.py export-folder` and `main.py import-folder`.** One folder — its files, file and index records, and every chunk with its vector and keyword vector — goes into one archive (`folio-folder-<name>-<UTC time>.tar`, with a manifest: Folio version, embedding model and dimension, segmenter, counts, a SHA-256 per entry; no owner). `import-folder --owner <sub|console>` adds it to the same or another Folio as a new folder: `<name>-2`, `-3`, … when that owner already has the name, new file ids, chunks pointed at the new files and folder, nothing embedded again. It is refused when this Folio uses another embedding model or dimension (`--files-only` imports the files without the index, to index here), when it comes from a newer Folio, or when an entry is damaged; it runs in one transaction and leaves nothing behind on failure. The export is refused while an index job runs on the folder. See [docs/backup.md](docs/backup.md#exporting-and-importing-one-folder).
- **Export and import a folder in the console (#53).** On **Folders**, **Export** (on a folder's row and its own page) downloads the archive `main.py export-folder` writes, and **Import** adds one as a new folder. You can export only your own folders, and an imported folder always belongs to the signed-in person (`console` in open mode), never to anything in the request. Another embedding model or dimension is refused with an **Import files only, then index** option (the console then indexes the folder with this Folio's model); an export from a newer Folio and a damaged archive are refused; an export is refused with 409 while an index job runs on the folder. The upload is streamed to a temporary file in `storage/.folio-work/` and refused with 413 past `database.backup.folder_import_max_mb` (2048 MB by default); temporary files are removed on every path, and an export nobody downloads is deleted after an hour. Endpoints: `POST /api/admin/manage/folders/{id}/export`, `GET /api/admin/manage/exports/{export_id}` (one download), `POST /api/admin/manage/folders/import` (raw `application/x-tar` body; `name`, `files_only`). Cookie writes keep the CSRF rules; a Bearer token works too. See [docs/backup.md](docs/backup.md#in-the-console).
- **Scheduled backups.** `database.backup.enabled: true` makes the server back up every `interval_hours` (24) into `database.backup.dir` (`backups/`) and keep the newest `keep` (7) timestamped archives. It waits while an index job runs (backing up anyway after 6 hours). `GET /health/detailed` gains a `backup` block — the newest archive, and with the schedule on the last result and the next run; a failed or overdue backup makes it `degraded`.
- **`rag.asr.chinese_conversion`** (`s2twp` by default, or `none`): whisper writes Simplified Chinese, so transcripts are converted to Traditional Chinese with Taiwan phrasing (OpenCC) before indexing. Text without Chinese characters (English) is never changed. Live from the console's Settings page.
- **`rag.asr.ca_file` (`ASR_CA_FILE`)**: a PEM CA certificate added to the default trust for the speech-to-text endpoint, for a server with its own CA such as Forgeyard's (`SSL_CERT_FILE` would replace the whole trust store for every model call). A missing or unreadable file fails the transcription; it never falls back to unverified TLS. The console's **Test** button uses it too.
- **`ASR_MODEL`** sets `rag.asr.model` from `.env`, like the other model roles.
- **PDFs and images through a vision model or the text layer (#7, part 2).** With `rag.parsing.vision` configured (a model and a `base_url`; env `VISION_MODEL`, `VISION_BASE_URL`, `VISION_API_KEY`), every PDF page and every image is transcribed to Markdown by that OpenAI-compatible vision model, in every profile. Without one, PDFs are read from their **text layer** with PDFium (no model, no torch): paragraphs are rebuilt from the lines (CJK joined without spaces, PDFium's hyphen marks kept), a table becomes plain text row by row, and every chunk keeps its page for citations. A page without a usable text layer (a scan, a broken font encoding) is indexed as a visible marker, `[Page N: no text layer …; set rag.parsing.vision … to read it.]`, and the file's warning names those pages; a PDF where no page has text **fails indexing** with that advice and is never indexed empty. **Images are refused at upload with 422** while no vision model is configured (single upload, batch `failed_uploads`, console), and a stored image fails indexing with the same message. `rag.parsing.pdf` is now `auto` (default: the vision model when configured, else the text layer), `vision` (always the model; refused at startup and in the console without one) or `text` (always the text layer; images still go to the model). The startup log, the console's Settings (model roles), Health and Overview show the mode in effect: the vision model's name, or "text layer only". **`rag.parsing.dpi` now defaults to 200** (was 150): on a degraded scan rendered at 150 dpi Qwen3-VL-8B left out a whole block of a Chinese page (character F1 0.876), at 200 dpi it read the page perfectly; pages cost about 1.8× the image tokens.
- **`rag.parsing.vision.ca_file` (`VISION_CA_FILE`)**: a private CA (Forgeyard's own) added to the default trust for the vision model, in indexing, the console's **Test** button and the Health check. A wrong key fails the file naming `rag.parsing.vision` `api_key`; an untrusted certificate fails it at once naming `ca_file`; an endpoint that cannot be reached for any page fails it with its address. None leaves an empty index.
- **[Upgrading to 1.5](docs/migrate-1.5.md)** (and zh-TW) replaces *Moving speech-to-text to an endpoint* (`docs/migrate-asr.md` now points to it): a vision model on Forgeyard (Qwen3-VL-8B, a key limited to it, `VISION_*`, its CA), what happens to an old configuration, and whisper-large-v3-turbo for speech, or OpenAI, speaches or vLLM.
- `scripts/eval_ocr.py`: character error rate and character F1 of the vision model (or the text layer) against the public eval PDFs' own text layer, on the clean pages or on degraded scans it makes from them ([evals/README.md](evals/README.md)).

### Removed
- **Breaking: the built-in speech-to-text (#7, part 1).** `rag.asr.provider: fireredasr` and `docling-whisper` are gone, with the vendored FireRedASR (`vendor/fireredasr_src`), `kaldiio`, `kaldi-native-fbank`, `sentencepiece`, docling's `[asr]` extra (openai-whisper, mlx-whisper, numba and the rest) and the Whisper model files under `assets/whisper_models`. Audio goes only to an OpenAI-compatible `POST {base_url}/audio/transcriptions` (`rag.asr`). Measured on Google FLEURS (100 zh + 100 en clips), whisper-large-v3-turbo served by Forgeyard beat the built-in FireRedASR-AED-L: English WER 5.8 % vs 11.1 %, Chinese CER 9.1 % vs 12.0 %. A configuration that still names an old provider **stops the start** with a message pointing at [the migration guide](docs/migrate-asr.md); `scripts/split_config.py` rewrites it to `openai-compatible` and says so, and a provider stored on the console's Settings page is deleted at startup with a warning (the console no longer offers a provider choice).
- **Breaking: `POST /v1/transcriptions/general`.** It answers **410 Gone** with a pointer to the migration guide; call the transcription endpoint directly.
- **Breaking: docling's in-process PDF and image models (#7, part 2).** The layout model, TableFormer and RapidOCR are gone in every profile, with the `docling` package of the `local` extra (and `docling-ibm-models`, `rapidocr`, `opencv-python`, `accelerate` and the rest it pulled in), `torchvision` and `torchaudio` (nothing in-process uses them any more; torch stays for HuggingFace embeddings and CKIP), the `assets/docling_models` lookup, the start-up warm-up, the GPU device and out-of-memory retry plumbing, and `scripts/probe_gpu_pipeline.py`. docling stays for Office, OpenDocument, HTML, Markdown, e-mail and e-book files through its model-free backends. Measured on 8 pages of the public eval PDFs (clean and degraded, Chinese and English): Qwen3-VL-8B on Forgeyard misread no character, while RapidOCR fell to a character F1 of 0.935–0.970 on the degraded Chinese pages. **A `rag.docling` section, `rag.parsing.images`, or `rag.parsing.pdf: local` / `cloud` stops the start** with a pointer to [the migration guide](docs/migrate-1.5.md) (`hf_offline` → set `HF_HUB_OFFLINE=1`); `scripts/split_config.py` drops them and says so; such values stored on the console's Settings page are deleted at startup with a warning. `DOCLING_DEVICE` is no longer read.
- **Breaking: the rest of `/v1`.** `POST /v1/ocr/general` and `GET /v1/models` answer **410 Gone** with a `Link` to the migration guide and what to call instead, like `/v1/transcriptions/general`. The `Deprecation` headers and `[DEPRECATION]` log lines of 1.4.2 are gone with them.

### Changed
- **Breaking: audio is refused at upload while speech-to-text cannot transcribe it.** Without `rag.asr.base_url` (the new default: provider `openai-compatible`, endpoint, key and model from `ASR_BASE_URL`, `ASR_API_KEY` and `ASR_MODEL`), or with `rag.asr.enabled: false`, uploading `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg` or `.flac` answers **422** with what to set (REST, batch and console uploads); nothing is stored, so no failed or empty entry is left. The server starts either way, and Health shows speech-to-text as *Not set*. An audio file stored earlier fails indexing with the same message.
- A wrong speech-to-text key (HTTP 401/403) fails the file with "check rag.asr.api_key", and an unreachable endpoint names it, instead of a bare HTTP or connection error.
- **Breaking: the configuration is six files, and secrets live in `.env` only.** `config/config.yaml` (about 300 lines) is replaced by `config/database.yaml`, `auth.yaml`, `models.yaml`, `mcp.yaml`, `retrieval.yaml` and `system.yaml`, merged into one configuration at startup (same settings, same shape). Every secret and per-machine value — database URL, MCP Gate issuer and audience, revocation client, model endpoints and keys, GPU devices — is a `${VAR:-default}` reference read from the environment or `.env` (`.env.example` lists all of them), so every file under `config/` is safe to commit. A setting written in two files stops startup with both file names; a missing file stops it too. `main.py --config <file>` became `--config-dir <dir>`, as did the eval scripts'. **The old `config/config.yaml` is not read**: if it is still there, startup logs an error saying it is ignored. `scripts/split_config.py` converts it into the six files plus `.env` lines (written with mode 600, never printed) and checks field by field that the result loads to the same configuration. See [Upgrading from 1.4](docs/configuration.md#upgrading-from-14).
- **Breaking: module wiring moved into code.** Which router or MCP tool registration each module loads is now `src/config/modules.py`; `config/mcp.yaml` only lists `modules.enabled`. A wiring block or an unknown module name there is refused at startup.
- **Breaking: two LLM roles instead of four.** `rag.answer_llm` and `rag.eval_llm` are removed: answers (Search Playground) and evaluation use `rag.llm`. `rag.contextual_llm` stays as the optional model for contextual prefixes; its help text in the console and in `models.yaml` says it only writes one short sentence of context per chunk, so a small, fast model is enough. Settings stored for the removed roles are deleted at startup with a warning; `GET /api/admin/settings` and the Model roles panel no longer list them (the panel now shows the LLM itself). Old `/settings/answer-llm` and `/settings/eval-llm` links open the Models tab.
- An empty `${VAR:-}` for a model endpoint, key or model name, or for `database.port`, now means "not set".
- **PyMuPDF (AGPL-3.0) is no longer a dependency.** Folio is MIT, but every install shipped PyMuPDF for two small jobs: the page total of the indexing progress bar and rendering PDF pages to PNG for the vision model (`rag.parsing`, cloud profile). Both now use PDFium through `pypdfium2` (Apache-2.0 / BSD-3-Clause), which docling's PDF backend already used and which is now a direct core dependency. Behaviour is the same: the same page counts, the same image sizes at `rag.parsing.dpi` (rendered at dpi/72, partial pixels rounded up), PNG, the same "PDF is password-protected" error. On the public eval PDFs every page rendered at 150 dpi has the same size as before and differs only in anti-aliasing (mean difference 1.0–1.5 of 255). PDFium is not thread-safe, so Folio's renders take the same lock as docling's PDF parsing.

### Fixed
- `GET /api/admin/overview` reported the speech-to-text provider as `null` since part 1 of #7 (the provider is no longer a setting, so it was missing from the effective settings it was read from); it now says `openai-compatible`, the only one.
- **A deleted folder stayed searchable by name for up to five minutes (#57).** Deleting a folder left its cached lookups and cached query results in memory, so `POST /api/rag/query` with its name returned the deleted folder's chunks for a query asked before, and 200 with no results for others, instead of 404; a new folder created with the same name returned the old folder's chunks too. Only the owner saw them (the caches are per owner and per folder), and a restart cleared them; the rows, the vector table and the files were already removed. Deleting a folder now drops its caches, and creating one replaces a stale entry of the same name.
- **`main.py backup`, `main.py restore` and scheduled backups work in the Docker image (#55).** The image now has the PostgreSQL 17 client tools (`pg_dump`, `pg_restore`, `psql`; newer than the bundled pg16 server, which is fine) on `PATH`, and archives go to `/app/backups`, a volume (`folio-backups` in `docker-compose.yml`) writable by the image's user. `restore` no longer renames `storage/` (in Docker a volume's mount point) or stages next to it (`/app`, not writable): it unpacks into `storage/.folio-work/restore-<time>` and swaps the directory's *contents* on one filesystem, the previous ones going to `storage/.folio-work/before-restore-<time>/` (never deleted); a failed move puts everything back. A backup directory Folio cannot write is a clear refusal instead of a traceback. The schedule can be switched on from `.env`: `FOLIO_BACKUP_ENABLED`, `FOLIO_BACKUP_INTERVAL_HOURS`, `FOLIO_BACKUP_KEEP`. [docs/deploy.md](docs/deploy.md#backups) shows `docker compose exec folio python main.py backup` and the restore in a one-off container, with the manual method kept as an alternative. The image grows by about 57 MB.
- **`main.py import-folder` failed in the Docker image.** It unpacked next to `storage/` (`/app`, not writable by the image's user, and another filesystem than the storage volume, so the files could not be moved into place). Imports now unpack into `storage/.folio-work/`, Folio's scratch directory inside `storage/`, which the console's exports and uploads use too; backups leave it out and the startup storage check ignores it.
- **`main.py backup` / `restore` / `export-folder` / `import-folder` failed in the Docker image** with `PermissionError: 'logs'`: they wrote log files into the working directory. They now follow `FOLIO_LOG_DIR` like the server (empty in the image: no log files).
- Console: on a phone the Folders header cut off **+ New Folder** (the header did not wrap); the search box now takes its own line.
- **OAuth clients were sent to the bind address.** The 401 challenge on `/mcp` (`resource_metadata`) and the protected-resource document at `/.well-known/oauth-protected-resource/mcp` named `http://127.0.0.1:<port>`, built from the bind address, so behind a reverse proxy or in a container an OAuth client looked for the metadata in the wrong place and asked MCP Gate for the wrong resource. Both now name the public address the audience (`auth.audience`) gives, when it ends in `/mcp`.
- **`profile: cloud` without an `rag.asr` section could not index or search.** The profile's default speech-to-text section is disabled and has no endpoint, and building the indexer still demanded one (`rag.asr.provider=openai-compatible requires base_url`), so every indexing job and query failed. A disabled `rag.asr` now needs no endpoint. Found by the Docker smoke test.
- **Upgrade notices now reach the log files.** The error about an old `config/config.yaml` left behind, the warnings about removed sections (`rag.answer_llm`, `rag.eval_llm`) and the `[PROFILE]` warnings were logged while the configuration was loading, before the log files were set up from it, so they appeared only in the terminal. They still do, and are now logged again, once, in `logs/server/` as soon as logging is set up.

### Documentation
- README's Licence section lists the third-party licences of optional parts (CKIP is GPL-3.0, NVIDIA's CUDA libraries) and of the Docker image.

## [1.4.2] — 2026-11-13

### Security
- **Model key settings are tied to config.yaml.** A runtime settings change (the console's Settings page or `PUT /api/admin/settings`, `rag:admin` only) could make a model key read more of the server's environment than intended. A `${VAR}` key reference set at runtime is now accepted only for a variable that config.yaml uses as a model key, for the server config.yaml uses it with; a role moved to another server loses its key unless the same change gives a new one; refused references all get one generic error. Stored settings that break the rule are skipped at startup with a warning. Resetting a key now restores config.yaml's reference (under `profile: cloud` the reset used to fail with 422). See `docs/configuration.md`.

- **Dependency advisories fixed.** The dependency audit no longer accepts any advisory (`.github/pip-audit-ignore.txt` is empty).
  - transformers 4.57.6 → 5.22.2 (`--extra local`; with huggingface-hub 0.36.2 → 1.33.0 and tokenizers 0.22.2 → 0.23.3). It drops the six accepted transformers advisories (PYSEC-2025-217, PYSEC-2026-2288, -2289, -2290, -3929, -4174). No code change was needed: CKIP word segmentation, HuggingFace embeddings, docling layout/table/OCR conversion and chunk token counts give the same output as on 4.57.6.
  - torch in the `cuda` group 2.8.0+cu126 → 2.14.1+cu130, with torchvision 0.23.0 → 0.29.1, torchaudio 2.8.0 → 2.11.0 and triton 3.4.0 → 3.8.0 (GHSA-63cw-57p8-fm3p and the `lstm_cell`, `unpack_sequence` and `jit.script` advisories). The group now installs from PyTorch's CUDA 13.0 index, which needs an NVIDIA driver ≥ 580; PyTorch publishes 2.14 for CUDA 13.0 only.
  - Mako 1.4.1 → 1.4.3 (via alembic; GHSA-5639-2j2p-m4mx) and soupsieve 2.9.2 → 4.1 (via beautifulsoup4; CVE-2026-126190, CVE-2026-126192), held there by `[tool.uv] constraint-dependencies`.

### Added
- **Changing the embedding model marks the files that need re-indexing.** A new embedding model (or dimension) left every folder indexed with the old one without any sign, although its vectors no longer match the queries. Each file's index record already kept the embedding model; it now also keeps the dimension (`FileIndices.embedding_dimension`, migration `20261113e0b001`, which fills it in for existing files from each folder's pgvector table). A file indexed with another model or dimension than the configured one — config.yaml or the Settings page, effective at once — is flagged **Re-index recommended** exactly like a file from an older chunking pipeline: the console's per-file badge and the folder list's **N stale** count, `reindex_recommended` in `GET /api/rag/file/{id}/index/status`, `GET /api/rag/indexed-files` and `GET /api/admin/folders/{id}/files`, and `reindex_recommended_files` in `GET /api/admin/folders`. A new `reindex_reason` (`embedding` or `pipeline`) says which, and the badge's tooltip names the model the file was indexed with. Switching back clears the flag; files whose model or dimension was never recorded are not flagged for it.

### Fixed
- **Searching a folder that was never indexed returns an empty result.** A folder's vector table is created by its first indexing run; until then an MCP search answered `internal_error` (`UndefinedTable`) and `POST /api/rag/query` (and the console's Search) answered 404 "Vector store table missing". Both now return the normal empty result: MCP with `results: []`, `low_relevance: true` and a `_hint` saying the folder has nothing indexed yet; REST with 200, `results: []`, the new `not_indexed: true` and the message "Query returned 0 results: this folder has nothing indexed yet". The missing table is recognised by PostgreSQL's SQLSTATE (42P01) and only when it is that folder's own table, so any other missing relation still fails. These searches are not recorded in the query analytics (no false knowledge gap) and are never cached, so the folder answers as soon as its first file is indexed.
- **Large uploads no longer sit in memory.** The upload endpoints read the whole file into memory before the 100 MB check, so a 120 MB upload raised the server's memory by ~120 MB and was read to the end before it was refused. Uploads are now copied from the request's spooled part to storage in 1 MiB pieces, with the size counted (and the SHA-256 computed) on the way; the copy stops and the partial file is deleted once it crosses the limit. The single-file upload routes (REST `POST /api/folders/{id}/file` and the console's) refuse a request whose `Content-Length` is already over the limit without reading it, and cut off a streamed (chunked) body as soon as it crosses the limit. The answer is the same as before: **413** `File size exceeds limit (100.0MB)`; the batch route still reports an oversized file in `failed_uploads`. A file whose record cannot be written is now removed from disk instead of being left behind.

### Deprecated
- **The built-in OCR, the built-in speech-to-text and the `/v1` media endpoints are removed in 1.5.** Nothing changes in 1.4.x except the notice. Instead of the built-in OCR (docling's RapidOCR with local PDF/image parsing), use an OpenAI-compatible vision model: `rag.parsing.pdf` / `rag.parsing.images: cloud` with `rag.parsing.vision`, for example Qwen3-VL served by Forgeyard. Instead of FireRedASR / docling-whisper, use an OpenAI-compatible transcription endpoint: `rag.asr.provider: openai-compatible`. Instead of `POST /v1/ocr/general`, `POST /v1/transcriptions/general` and `GET /v1/models`, call those models directly. The server says so in the startup log (once for each of them the configuration uses), with one warning per process on the first local OCR setup, the first in-process transcription and the first `/v1` call, and with `Deprecation` (RFC 9745) and `Link: rel="deprecation"` headers on every `/v1` response. The details are in `docs/api.md` (and the zh-TW version) and in both READMEs.

### Docs
- **Roadmap and README rewritten.** `ROADMAP.md` and the new `ROADMAP.zh-TW.md` list what each released version brought, the agreed plan from 1.4.2 to 1.10 (each item has an issue in its GitHub milestone), what comes later and the known limitations; the Graph RAG decision gate is kept. The READMEs are shorter, with badges, a console screenshot, a quick start and deployment options. The reference material moved, in English and Traditional Chinese, to `docs/how-it-works.md`, `docs/configuration.md`, `docs/auth.md`, `docs/console.md`, `docs/api.md` and `docs/development.md`. Corrected on the way: the API docs at `/docs` are always on (there is no `ENABLE_API_DOCS`), and folders still keyed per token are those from before 1.4.1, not 1.5.

## [1.4.1] — 2026-11-09

### Changed
- **Folders belong to the person, not to one token.** A folder's owner was the `jti` of the token that created it, so every token saw its own empty set: an OAuth-connected MCP client lost its folders when its 15-minute access token was refreshed (and saw no `Folio_<folder>` tools at all), and two PATs of the same user could not see each other's folders. The owner is now the token's `sub` — the MCP Gate user — stored as `sub:<sub>`, so all of a user's tokens, PATs and OAuth sign-ins alike, see the same folders over REST, `/mcp` and the console. A `client_credentials` token's `sub` is its client id, so such a client owns its own folders. A token without a `sub` is refused for folder operations (REST 401, MCP `unauthorized`, console `missing_sub`). New folders' files live under `storage/sub_<sub>/`. `rag:admin` still never grants other people's folders; open (`auth.enabled: false`) mode is unchanged.
- **Revoking a token no longer hides its folders.** They belong to the person and stay reachable with their other tokens; delete the folders or disable the user in MCP Gate to take them away.
- **Existing folders move on first use.** Nothing is migrated in bulk. The first verified request carrying a token whose `jti` still owns folders (REST, the `/mcp` tool list or a tool call, console sign-in or session) moves all of them to that token's `sub` — rows, storage directory, stored file paths and MCP tools — in one transaction, once; concurrent requests are serialised per person (in-process lock plus a PostgreSQL advisory lock, rows locked `FOR UPDATE`). When the person already has a folder of that name, the moved one is renamed to the next free name (`docs-2`, `docs-3`, …) and the Audit Log records `RENAME folder:<id> <old> → <new>`; folders are never merged. Folders of tokens that are never used again stay under their old key; admins see how many on the Overview (`legacy_owned_folders` in `GET /api/admin/overview`).

### Fixed
- Renaming a folder left its old name in the folder lookup cache for up to five minutes.
- **A folder could be renamed to a name its owner already used** (creating one was refused). The MCP tool registry, the storage directory and name-based queries are keyed on (owner, name), so renaming either twin away removed the other's `Folio_<name>` tool, and the refused directory move still rewrote the files' stored paths into the other folder's directory. Renames to a taken name now get **409**, as creating one does (create returned 400; the API documented 409). A rename whose directory cannot be moved now changes nothing and gets 409 instead of half-applying.
- **Uploading a file whose name is already in the folder returned 200 and kept both** — files are stored under their own uuid, so every search returned the passage twice. It now gets **409** ("already in this folder; delete it first to replace it"), checked before anything is written; a batch upload reports it per file and keeps going.

- **Answers came back in the context's language instead of the question's.** An English question over Chinese documents got a Chinese answer — in Simplified characters. The answer prompt now names the language from the question's own script (English and other Latin-alphabet questions are told not to answer in Chinese, Japanese or Korean; a Chinese question too short to show its script follows the documents'), and Simplified characters that slip into a Traditional Chinese answer are converted, for the console's streamed answers too.
- **Context prefixes were thrown away for mainly English chunks with one Chinese line.** The script check counted any non-Latin character as the chunk's script, so the correct English prefix was rejected as a mismatch and the chunk was indexed without context (5 of 18 files in the QA run). The check now uses the script a chunk is mostly written in.

- **Console pages scrolled sideways.** One unbreakable string widened its column and then the page: Analytics grew to ~15,000 px with a long knowledge-gap query, Jobs' message line and the Search box ran off a phone screen, and the folder's file table squeezed file names to two letters. Columns now shrink and long text wraps; on a phone the Search bar and the Analytics filters wrap, job messages wrap, the file table drops Chunks, Size and Indexed At, and hover tooltips are not drawn (a hidden one near the right edge widened the page; phones cannot hover).
- The Overview's "Retrieval Shape" claimed a fixed `hybrid .75/.25` weighting; it now shows the fusion in use (`/api/admin/overview` gains `retrieval.fusion`). The Jobs page no longer says admins see every folder (they have not since 1.2.0).
- `/admin` without the trailing slash, which the README links to, answered 404; it now redirects to `/admin/`.

- A query the MCP tool refused (e.g. too long) was recorded as a zero-result search and listed as a knowledge gap.
- `mode=read` on a file without indexed content (failed or not yet indexed) returned empty text with the hint "Full content loaded."; the hint now says the file has no indexed content.
- Re-indexing an unchanged file answered `status: already_indexed_same_content` with the message "File indexed successfully with N chunks"; the message now says it was not re-indexed and how to force it.
- A bad `folder_id` on `GET /api/rag/indexed-files` listed the validation error twice.

- **`/v1` media endpoints:**
  - speech-to-text reported `model: whisper-turbo` and `/v1/models` listed Whisper while the configured provider (e.g. FireRedASR) did the work; both now name the provider in use;
  - audio that cannot be decoded and PDFs or images that cannot be opened got a 500 (the audio one with ffmpeg's stderr in the body); they now get **422** with a plain message, checked before the models run;
  - other failures no longer echo the exception text (it stays in the server log);
  - an unknown `response_format` was ignored (json came back); it is now **400**.

### Security
- **Signing out ends the console session on the server.** Sessions are stateless signed cookies, so signing out only removed the cookie from the browser and a copy kept working for up to `auth.console.session_hours`. Each session now carries its own id, and signing out records it (in `storage/.console_ended_sessions`, mode 0600, until the session would have expired) so a copied cookie gets 401 `session_ended`, also after a restart. Other sessions of the same token stay signed in. **Sessions issued by earlier versions cannot be ended this way and are no longer accepted: everyone signs in again once after upgrading.**

## [1.4.0] — 2026-11-09

### Added
- **Lint in CI.** `pyproject.toml` gains a `[tool.ruff]` section with the same correctness-only rules as MCP Gate, AnyDoc and Packwright (`E4`, `E7`, `E9`, `F`), and a *Lint (ruff)* job runs `ruff check` on every backend change. The 64 existing findings are fixed: statements joined with `;` or after `if …:` split onto their own lines (the AST of every such file is unchanged), an unused name and an unused mock binding removed, a duplicate `threading` import in `docling_loader.py`, an import placed after a skip marker in a test, f-strings without placeholders, an ambiguous `l`, and a malformed `# noqa` in `asr_provider.py` that ruff could not read. `main.py`, `db/migrate.py` and the Alembic `env.py` keep their late imports on purpose (they set up `sys.path`, the working directory or allocator variables first).
- **Dependency audit in CI** (`.github/workflows/audit.yml`): `pip-audit` on the locked runtime dependencies including the `local` extra, and `npm audit` (production, high and above) on the console. It runs when dependencies change and every Monday, since a new advisory against a locked version appears without any change here. Accepted advisories live in `.github/pip-audit-ignore.txt`, one per line with the reason: the transformers 4.x advisories (the package is pinned below 5) all need an attacker-controlled model repository or code paths Folio does not use,. The setuptools advisories are fixed, not accepted: setuptools is 84.2.1 since the ROCm change below.

### Changed
- **ROCm builds use torch 2.13** (`rocm-r714`: `torch[device-all]==2.13.0+rocm7.14.0`, torchvision 0.28.0; torchaudio stays 2.11.0, the newest AMD ships). AMD's 2.11 and 2.12 builds require `setuptools<82`, and because one lock serves every GPU group, that cap held CPU and CUDA installs on setuptools 81 too.

### Removed
- **The `rocm-r713` group (ROCm 7.13).** Its newest torch is 2.11, which has the same setuptools cap. Use `rocm-r714`.

### Security
- **setuptools 81 → 84.2.1** in every group (PYSEC-2026-3447, GHSA-xmj3-9gf7-h52w), kept there by `constraint-dependencies = ["setuptools>=84.1"]` in `[tool.uv]`. setuptools 84 no longer ships `pkg_resources`; the only runtime dependency importing it, jieba, falls back to reading its dictionary directly.

## [1.3.0] — 2026-11-05

### Added
- **New upload formats from docling 2.146**, each parsed end to end first: **RTF** (docling's Word backend through LibreOffice, like `.doc`; headings and tables survive), **MHTML / MHT** web archives (the HTML part is indexed; local and remote references are never fetched), **GIF** (OCR on every frame, like a multi-page TIFF; the cloud parser counts frames against `rag.parsing.max_pages_per_file`), **`.markdown`**, and **Excel templates** `.xltx` / `.xltm`.
- MHTML is decoded with the charset its HTML part declares. docling's MHTML backend ignored it, so a short Chinese page without `<meta charset>` came out as Thai (cp874) — the failure `_declare_html_utf8` already fixed for plain HTML.

### Security
- **Dependency advisories fixed within the current major versions** (pip-audit: 168 → 89 advisories; the remaining ones need pillow 13, transformers 5, filelock 4 and setuptools 84, which follow separately). Upgraded: pyjwt 2.13.0 → 2.15.1 (the console and MCP token verifiers use it), pypdf 6.18.0 → 6.21.4, docling 2.126.0 → 2.146.0 (with docling-core 2.105, docling-parse 7.24), authlib 1.8.0 → 1.9.4, joserfc 1.7.5 → 1.8.0, aiohttp 3.14.3 → 3.14.5, urllib3 2.7.0 → 2.8.0, nltk 3.10.3 → 3.10.4, multidict 6.8.0 → 6.9.1, dnspython 2.8.0 → 2.9.2, opentelemetry-api 1.44.0 → 1.45.2 and banks 2.5.0 → 2.5.1.
- **pillow 12.2.0 → 13.0.0 and filelock 3.32.6 → 4.2.8** (major versions; 77 advisories). pillow was pinned to 12.2.0 since the first commit with no recorded reason; the pin becomes `>=13.0.0` (docling-ibm-models moves to 4.0.4 with it). Cloud-parser page rendering (multi-frame TIFF, RGBA/palette, oversized images, PDF pages) and Docling parsing of the eval corpus are unchanged on 13.0. pip-audit: 89 → 12 advisories; what remains needs transformers 5 (pinned `<5` until sentence-transformers / llama-index / CKIP are checked against it) or setuptools 84 (conflicts with the ROCm torch builds).
- **uv installs by copying** (`[tool.uv] link-mode = "copy"`). NLTK 3.10.4 refuses to open a data file with more than one hard link, and uv hard-links packages from its cache whenever the cache and the venv share a filesystem (CI, Docker), which broke the NLTK stopwords that llama-index ships. The same NLTK release also refuses data owned or writable by another account: run Folio as the user that owns `.venv` (README → Install).
- Docling 2.146 changes chunk text slightly: bare URLs and email addresses become Markdown links (`[url](url)`), and spaces between CJK characters in PDFs are dropped. Measured on the golden set with every context prefix regenerated, twice: R@10 0.981 → 0.987 in both runs, R@5 0.965 → 0.973 / 0.976, nDCG@10 0.935 → 0.940 / 0.934. Every per-question difference is within the run-to-run noise of regenerating the prefixes. Tokens per call rose 1–2%, and the 0.9 relevance cutoff behaves the same.
- Docling 2.146 lists new input formats. Each was parsed end to end before it was accepted (see *Added*); Keynote, Numbers (need the `docling[format-iwork]` extra) and AFP (mainframe print stream) stay rejected.

## [1.2.0] — 2026-11-04

### Security
- Console dependencies: React Router 6 → 7.18 (open redirect via a backslash in `<Link>` /
  `useNavigate`, the only advisory that reached the shipped bundle), Vite 6.4.3 → 6.4.5 (dev
  server path traversal / `fs.deny` bypasses), Vitest 2 → 5 (UI-server file read, Tinypool
  prototype pollution, mock path traversal), plus `source-map-js` and `postcss-selector-parser`.
  `npm audit` reports 0 vulnerabilities (was 10: 2 critical, 2 high). Console development now
  needs Node.js 22.12+ (CI moves from Node 20 to 22).
- Console aggregates (Overview KPIs and trend, Index Jobs, Query Analytics) are now limited to the signed-in token's own folders for `rag:admin` tokens too. Before, an admin token saw every owner's counts, job folder names and search queries, contrary to the rule that `rag:admin` unlocks global settings only. Storage totals and the settings audit log stay admin-only.

### Search latency — MCP search p50 ~500 → ~330 ms, p95 ~600 → ~400 ms
Same instance, interleaved runs, quality unchanged on the golden set (R@5 0.976, R@10
0.981, nDCG@10 0.938, zh→en R@5 0.90; MRR@10 0.938 → 0.939). Per-stage table and the
rejected ideas in `evals/baselines/rag-2026-11-04-search-latency.md`.

- **Rerank pool per list** (new `rag.retrieval.rerank_pool`, default `per_list`): the
  cross-encoder scores the dense top `rerank_dense_candidates` (default 30, at least
  3 × `top_k`) plus the BM25 top `rerank_sparse_candidates` (default 10) — about 35
  pairs — instead of the top 60 of the fused list. The deep pool exists for
  dense-only hits (cross-lingual, paraphrased), which RRF ranks below everything both
  lists found; cutting each list on its own reaches them with half the pairs. A
  vLLM score call costs ~6 ms per pair whatever the length, so the rerank step went
  from ~360 to ~225 ms p50. All three keys are live (console *Settings → Retrieval*);
  `rerank_pool: fused` restores the old pool (`rerank_candidates` keeps its meaning).
  With `top_k=20` the dense side is 60 deep, so that path scores slightly more pairs
  than before. A failed rerank still falls back to the fused order.
- The MCP search reads the auto-merge parents and neighbour rows for every candidate
  **while the reranker runs** (two concurrent queries, a superset of what the final
  top_k needs) instead of three sequential queries after it (~20 ms p50). If that
  read fails, the old queries run as before.
- **CKIP query segmentation runs on one dedicated thread.** On the CPU each thread
  that calls torch gets its own OpenMP worker pool; queries landing on different
  pool threads built several pools that fought over the cores (segmentation
  ~40 → ~140 ms p50, seconds on a busy host). Output is unchanged.
- The MCP search no longer waits for its QueryLog row (written in the background,
  flushed on shutdown).

### Retrieval quality and cost (Phase 1) — measured on the new golden set
Golden set: 205 questions over a public 19-document corpus (`evals/rag/`), baseline vs
this release on the same index host (`evals/baselines/rag-2026-11-03-*`):
MCP Recall@10 0.973 → **0.981**, Recall@5 0.957 → 0.976, nDCG@10 0.936 → 0.938,
Chinese-question/English-document Recall@10 0.80 → **0.90**; tokens per MCP search
8.2k → **2.6k** (duplicated text 48% → 7%); search p50 latency 461 → 685 ms (the
larger rerank pool). **Re-index every folder** (chunking v3, prompt v3); the console
flags them.

### Added
- **MCP search can say "nothing relevant found".** Every search response now
  carries `top_relevance` (the reranker's best score over all candidates, before
  `score_threshold`), `min_relevance` and `low_relevance` — `true` when nothing came
  back or `top_relevance` is below the new `rag.retrieval.min_relevance` (live-editable,
  console *Settings → Retrieval*; `0` = off, the shipped config sets `0.9` for
  mxbai-rerank-v2). The hint then tells the agent the folder most likely does not
  answer the question. Each reranked result carries `relevance`; results below the
  cutoff are marked `low_relevance: true`. Results are flagged, never dropped
  (`rerank.score_threshold` drops). New fields only — nothing renamed or removed. On
  the golden set (`evals/baselines/rag-2026-11-03-min-relevance.*`): out-of-scope
  questions flagged 0% → **100%**, answerable questions wrongly flagged 0%, R@5 / R@10
  unchanged (0.976 / 0.981); near-miss unanswerable questions (the right document, a
  detail it does not state) stay unflagged — the reranker scores them as relevant
  (best-score AUROC 0.79), so no cutoff separates them without losing recall. About
  +60 tokens per response.
- Eval harness v2: relevance-cutoff sweep (near-miss and out-of-scope rejection,
  answerable wrongly rejected, R@5/R@10 as if dropped) and 20 hand-written
  out-of-scope questions (`evals/rag/out_of_scope_qa.yaml`).
- Golden-set retrieval eval (`scripts/eval_retrieval.py`, `evals/rag/`), per-stage
  search timings in the trace, `docs/operations-postgres.md`.
- **MCP Gate revocation feed** (`auth.revocation`, off by default). A background
  poller mirrors MCP Gate's `POST /oauth/revoked` and rejects revoked tokens on
  `/mcp`, the REST API, console sign-in and existing console sessions, within one
  poll interval instead of at expiry (PATs can live a year). Needs a confidential
  client bound to Folio as its resource server; `fail_mode` `open` (default) or
  `closed`; status in `/health/detailed` under `checks.revocation`. See README →
  *Token revocation*.
- **Per-file Retry and Cancel in the console.** Retry (or Reindex) any idle
  file; cancel a queued or indexing file without stopping the rest of its job
  (`POST …/files/{id}/retry`, `POST …/files/{id}/cancel`, bulk
  `POST …/folders/{id}/retry`). Retries run as background jobs under the
  folder lock instead of inside the request.
- **"Interrupted" status.** Jobs that were running when the server stopped are
  marked `interrupted` (not `failed`), and so are the files they left
  unfinished, so the console offers Retry on them. Files cancelled one by one
  show as `cancelled`.
- **Rebuild FTS runs as a background job** (`kind: rebuild_fts`) with files
  done/total progress, cancel and heartbeats; the endpoint returns 202 and the
  job. A 5.6k-chunk folder used to outlive the HTTP timeout. New
  `GET …/folders/{id}/jobs/{job_id}` for polling.
- **Lookup indexes on vector tables** (`node_id`; `file_id` + `chunk_index`),
  added to existing tables by migration and to new ones after their first
  write. Neighbour expansion, read mode and per-file deletes no longer scan.
- **Backend CI** (`.github/workflows/backend.yml`): unit tests with the
  coverage gates and the integration group against pgvector. `uv.lock` is now
  committed.
- Phone-width console: a menu button opens the sidebar (it was unreachable
  below 900px).
- **Clickable answer citations** in the Search Playground; the non-streaming
  answer now shows its kept / dropped / confidence line too.
- **Knowledge gaps judged on relevance.** Query logs record the reranker's best
  score (`QueryLogs.top_score`, Alembic migration `20261102a1b2c6`, which also
  adopts the `QueryLogs` table into Alembic). Analytics lists a question as a gap
  when its latest search per folder returned nothing or scored below
  `rag.rerank.gap_threshold` (default 0.5); asking again after adding documents
  clears it. New *Knowledge Gaps* KPI on the Analytics page.
- **mxbai-rerank-v2 chat template.** `rag.rerank.auto_template` (default on)
  wraps queries and documents in the model's official Qwen chat prompt when the
  configured templates are the default or the old chat-less form. Scores become
  calibrated, so `score_threshold: 0.5` filters for that model.
- **Pluggable Chinese segmentation** — `rag.retrieval.segmenter: ckip | jieba |
  bigram` (default `ckip`, or `bigram` under `profile: cloud`; editable live). One function serves indexing,
  Rebuild FTS and queries; CKIP and jieba are imported only when selected
  (`jieba` is an optional extra) and `bigram` needs no model at all. Each
  folder's table records the segmenter that built its keyword index; the console
  flags folders that need *Rebuild FTS* after a switch
  (`GET /api/admin/manage/folders/{id}/fts`), and Rebuild FTS uses the
  configured segmenter.
- **REST auto-merge.** `POST /api/rag/query` applies the same auto-merge rule as
  the MCP search tool; `auto_merge` (true / false / null = follow
  `rag.retrieval.auto_merging.enabled`) overrides it per request. Merged results
  carry `node_role: "parent"` and `merged_from`.
- **Cloud profile** (`rag.profile: local | hybrid | cloud`). Every model role —
  embedding, contextual-prefix / answer / eval LLM (`rag.contextual_llm`,
  `rag.answer_llm`, `rag.eval_llm`, inheriting from `rag.llm`), reranker, document
  parsing (vision) and speech-to-text — takes an OpenAI-compatible `base_url`,
  `model`, `${ENV}` key, `timeout` and `max_retries`. `cloud` refuses in-process
  providers and literal API keys (startup fails; console writes get 422);
  `hybrid` warns about literal keys; `local` is the default and existing configs
  behave as before. See README → Cloud profile.
- **Cloud PDF and image parsing** (`rag.parsing`): a vision model transcribes every
  page; pages are stitched into one document (previous-page context, continued
  tables and paragraphs joined) so headings and breadcrumbs survive page breaks,
  chunks keep their start page, failed pages are retried and then marked, and
  per-file / per-day page caps bound the cost.
- **Rerank API styles** `rag.rerank.api: score | cohere | jina | generic` (+
  `endpoint_path`), behind the existing reranker.
- **Segmented cloud speech-to-text**: long recordings are uploaded in
  silence-aligned pieces with retries, and empty-despite-speech or looping
  transcripts are re-requested (`rag.asr.language`, `segment_seconds`, `timeout`,
  `max_retries`).
- **Cost guards for contextual prefixes**: `max_calls_per_file`,
  `max_tokens_per_day`. Chunks past a cap get no prefix that run; the next
  incremental re-index fills them in.
- **Per-role console settings and probes**: a Model Roles panel (where each role
  runs, key set / from which env var — never the key) and
  `POST /api/admin/probe/{role}`, which sends one minimal real request with the
  saved settings. Console key fields accept `${ENV_VAR}`; the reference is
  stored, not the key.
- `tests/test_cloud_profile_no_local_models.py` proves a cloud deployment imports
  no torch, transformers, sentence-transformers, docling models, Whisper,
  FireRedASR or CKIP, and that Chinese keyword search still segments (bigram).
- Under `profile: cloud` the Chinese segmenter defaults to the model-free
  `bigram`; an explicit `rag.retrieval.segmenter: ckip` is rejected at startup
  and in the console (422), pointing to `bigram` / `jieba` or to
  `profile: hybrid` with `uv sync --extra local`.
- **Console login.** The `/admin` console now signs in with an MCP Gate access
  token for this service (`POST /api/console/session`). The token is verified
  offline once and exchanged for an HttpOnly, SameSite=Strict session cookie
  that carries only its identity (jti / sub / scopes), never the token. Scripts
  can call `/api/admin/*` with `Authorization: Bearer <token>` instead.
  New settings `auth.console.{session_hours, session_secret, secure_cookie,
  admin_scope}`, all with defaults.
- **`rag:admin` scope.** Changing runtime settings, probing arbitrary endpoints,
  and reading the settings audit log and server-wide resources need it; without
  it Settings and System Health are read-only.
- **Section-aligned chunks with breadcrumbs.** Small chunks merge only within
  one section, and a merged chunk keeps the headings its pieces share; parents
  are grouped by section. Every leaf carries a breadcrumb (file › heading path,
  xlsx sheet names included) that is embedded and keyword-indexed with it, so
  same-structure documents (two product manuals, two price sheets) are told
  apart. Tables stay whole up to the full safe token window and are split at
  row boundaries beyond it.
- **Incremental re-indexing.** Re-indexing a file reuses the contextual prefix
  and embedding of every unchanged chunk (content hash + model keys); chunk ids
  are stable. Editing one section costs about one LLM call and one embedding.
- **Chunking pipeline version per file** (`FileIndices.pipeline_version`).
  Files indexed by an older pipeline show *Re-index recommended* in the console
  (with a per-file re-index button) and `reindex_recommended` in the REST status.
- **Parse warnings.** Pages docling could not parse are stored on the file
  (`FileIndices.index_warning`), shown as *Partial* in the console and returned
  as `warning` by the REST status endpoints.
- Bundled chunk-counting tokenizer (`resources/tokenizers/xlm-roberta`, the
  tokenizer of multilingual-e5 and bge-m3) and a `tokenizers` dependency.

### Changed
- **MCP search responses** are budgeted (`rag.retrieval.mcp_response_token_budget`,
  6000): neighbour windows stay inside the hit's section, overlapping windows merge per
  file, `expand_context_neighbors` defaults to 1, and original files are no longer
  attached by default (`return_resource_files: false`; when on, only the top hit's file,
  up to `resource_file_max_bytes`). Responses report `score_type`, `omitted_results` and
  `response_tokens_estimated`.
- **MCP tool contract**: `similarity_cutoff` is no longer advertised (accepted and
  ignored — it had no effect under rank fusion and rerank); `top_k` / `expand_context`
  defaults are read live; `top_k` is clamped to 1..20; read mode pages with
  `offset` / `next_offset`.
- **The tool payload is an explicit MCP text block.** Without an attachment, FastMCP
  used to deliver it double-encoded (`["{…}"]`).
- **Rerank pool**: the reranker sees max(3 × top_k, `rag.retrieval.rerank_candidates`
  = 60) fused candidates instead of 3 × top_k — cross-lingual hits sat at fused rank
  50+ and never reached it.
- **BM25**: one SQL statement (all-terms matches first), the folder's own stamped
  segmenter, and no bigrams across Chinese particles.
- **Chunking (pipeline v3)**: Chinese sentences split at 。！？；; no duplicated overlap
  in the plain-text/audio splitter; parents sized with the real tokenizer; CSV keeps
  its header row in every chunk; audio transcripts carry timestamps in ~5-minute
  blocks; one context prefix per split table.
- **Contextual prefixes** never use the model's reasoning text, are not cached when
  empty or failed, and failures surface as a file warning (prompt v3 regenerates
  prefixes cached by older versions).
- **Database**: all folder vector stores share the two engines (40 folders: 80 → 2
  backend connections); store cache is an LRU; indexing runs on its own thread pool
  and `max_concurrent_jobs` defaults to 4 (values above 32 are capped); QueryLogs,
  SettingsAudit and IndexJobs have retention (`database.retention.*`); duplicate
  FileIndices index dropped (migration `20261103d0b001`).
- Blocking DB / LLM calls moved off the event loop (console answers, query logging,
  folder ACL, adapters).
- **Renamed from Agentic RAG to Folio.** The console, MCP server name and
  instructions, API title, log banners and docs say Folio; the Python
  distribution is `folio-rag`. Per-folder MCP tools are now `Folio_<folder>`
  (clients pick the new names up on their next tool listing). A config.yaml
  that still has the old defaults (`app.tool_prefix: "Agentic"`,
  `app.name: "Agentic RAG"`, …) loads with the Folio values and logs a
  warning; a custom prefix is kept. Environment variables are now
  `FOLIO_CORE_DUMPS`, `FOLIO_INDEXING_CONCURRENCY`,
  `FOLIO_PER_FILE_TIMEOUT_SECONDS` and `FOLIO_JOB_TIMEOUT_SECONDS`; the old
  names still work with a deprecation warning. The console's saved theme moves
  to the `folio_theme` key on first load. Database names, the port, the
  audience URL and storage paths are unchanged.
- **The storage-root override is `FOLIO_STORAGE_ROOT`.** The previous variable
  is no longer read.
- **Evaluation scores the production search path.** Modes are `vector`,
  `bm25`, `rrf`, `rerank` (when a reranker is configured) and `production` — all
  through the shared hybrid search; `production` is the same call as
  `/api/rag/query` with the live fusion, rerank, thresholds and auto-merge (a
  merged section counts as a hit when it contains the gold chunk). The `hybrid`
  mode, which always equalled `vector`, is gone, and the old BM25 numbers skipped
  segmentation. Baseline deltas only compare runs on the same question set, k and
  harness version, so older runs are not compared with new ones. Generated
  questions follow the passage's language.
- **One retrieval path.** REST, the MCP search tool, the console Search
  Playground and the evaluation harness now all retrieve through
  `src/domain/rag/hybrid_search.py`. The MCP path used llama-index's native
  hybrid mode on the raw query (no Chinese segmentation, no RRF), so agents got
  almost no BM25 hits on Chinese questions.
- **BM25 rewritten.** Keyword search runs its own SQL over leaf chunks only,
  requires every query term first (AND) and falls back to any term (OR) to fill
  up, drops question / function words, and runs concurrently with the vector
  search. A BM25 failure now degrades to vector-only results instead of failing
  the query.
- `hybrid_fusion: concat` is now "dense hits, then BM25-only hits" (left for the
  reranker to order) instead of llama-index's native hybrid, which behaved as
  vector-only for Chinese. `hybrid_alpha` is deprecated and ignored.
- MCP tool names are always client-safe (`[A-Za-z0-9_-]`, max 64): folder names
  with spaces, CJK or symbols become `Folio_<ascii>_<hash>`. Tool
  descriptions are English.
- The settings API validates ranges and choices (e.g. `max_concurrent ≥ 1`,
  `score_threshold` 0–1, known providers — including the per-role LLM, vision
  and `openai-compatible` providers —, rerank API styles, parsing modes,
  timeouts / retries / page and token caps, http(s) URLs) and answers 422.
- Index-job progress ticks are written to the database at most every 5 s
  (status changes still immediately); SSE still sees every tick.
- `logging.max_size` / `logging.backup_count` now rotate and prune log files.
- `RuntimeSettings`, `SettingsAudit` and `QueryLogs` are created by Alembic.
- Coverage gate set to the measured 91% (it was 95% but never enforced).
- **The console is scoped to the signed-in token.** It shows and manages only
  the folders owned by the token's `jti` (the same ones REST / MCP callers with
  that token reach); folders it creates belong to it. The *Owner Token* field
  and the console's ability to act as any folder's owner are gone. Cross-folder
  views (overview, jobs, analytics) cover the whole server only for `rag:admin`.
- Settings changes are audited under the token's `sub`.
- Cookie-authenticated console writes require the `X-RAG-Console: 1` header and
  a same-origin `Origin` / `Referer` (CSRF protection).
- With `auth.enabled: false` the console stays open (dev mode) and the server
  logs a warning at startup.
- **Search results show the original document text.** The LLM contextual
  prefix is stored apart from the chunk text (`metadata.context_prefix`) and,
  with the breadcrumb, is used only to find the chunk (embedding, BM25,
  rerank). The console's chunk viewer shows it separately as *AI context*.
- **Contextual prefixes are written from the document outline plus the chunk's
  own section** (at most 12,000 characters around the chunk) instead of the
  first `max_doc_chars` of the document, with a language-neutral prompt that
  follows the document's language. Prompts are far shorter.
- A file's chunks are replaced in one transaction, with the full-text vector
  written in the same INSERT; parents are no longer keyword-searchable.
- With contextual retrieval on, a chunk's own text is capped at 330 tokens
  (was 380) to leave room for the breadcrumb in a 512-token embedding window.
- **Re-index existing folders** to get the new chunks, breadcrumbs and
  prefixes. Until then they keep working unchanged; the first re-index of a
  file after upgrading is a full one (older chunks have no content hash).
- `main.py` defaults `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Install: the in-process model stack is now the `local` extra.** Local and hybrid
  deployments install with `uv sync --extra local --group <gpu>`; a plain
  `uv sync` is the torch-free core for the cloud profile. A `uv sync --group <gpu>`
  without `--extra local` removes the local stack from an existing venv.
  `opencc` stays in the core install (no torch): the Simplified → Traditional
  repair of contextual prefixes runs in every profile. Backend CI installs
  `--extra local --extra jieba --group cpu`, and a third job runs the unit suite
  on the core install (the cloud-profile proof included).
- Startup logs where every model role runs and warms docling only when a role uses
  its local models; CKIP is not loaded under the cloud profile.
- The unauthenticated `/v1/ocr/general` answers 503 when PDFs/images are parsed
  in the cloud instead of spending the vision budget on anonymous uploads.
- **The authorization server is now called MCP Gate** (formerly MCP Center). Docs
  and log messages follow the new name; `src/auth/mcp_center_auth.py` is now
  `src/auth/mcp_gate_auth.py` and `McpCenterTokenVerifier` is
  `McpGateTokenVerifier`. Configuration and issued tokens are unaffected.

### Fixed
- `GET /health/detailed` reported `connection_pool` as `degraded` on every call and logged
  `Connection pool stats unavailable: 'QueuePool' object has no attribute 'checked_in_connections'`:
  it called pool methods that do not exist. It now reports `size`, `checked_in`, `checked_out` and
  `overflow` (extra connections beyond `pool_size`, never negative).
- 4xx instead of 500: playground parameters of the wrong type or range,
  queries over 2000 characters or over the embedding model's context window
  (422), unsupported upload types (415), oversized uploads (413), folder names
  over 255 characters (422).
- macOS (NFD) folder names such as "café" were rejected; names are now
  NFC-normalised. Upload file names drop client paths and control characters,
  and the download `Content-Disposition` escapes quotes.
- Resetting a setting whose whole section is missing from `config.yaml`
  returned 500 after deleting the override; `${ENV}` placeholders are now
  expanded on reset.
- "Reindex selected" started one inline reindex per file outside the folder
  lock; it is now a single queued job.
- The Jobs page cancel dialog said cancellation waits for the current file; it
  is immediate.
- Thirteen stale unit tests (English messages, the `content_type` key, env
  expansion, a missing Big5 sample).
- The REST query cache ignored fusion, `rrf_k`, the text-search config, the
  segmenter, the reranker threshold / templates and the merge rule, and was not
  cleared when retrieval, rerank or embedding settings changed at runtime —
  results could be stale for up to 5 minutes. The key now covers every
  result-affecting setting and such changes clear it.
- **Console answers (CRAG), both JSON and streaming:** citations kept their
  chunk's position among the *kept* chunks, so `[n]` pointed at the wrong result
  card once a chunk was dropped — chunks now keep their result-card number and
  are labelled with their source; citations of chunks the model was not given
  are removed and `[1, 3]` becomes `[1][3]`; a grader reply that is not a list
  of booleans (or `"false"` read as true) no longer yields `high` confidence but
  `unverified`; answers follow the question's language; `【n】` markers and
  Markdown bold are cleaned; an empty streamed answer gets an explanatory
  message instead of a blank card.
- MCP searches were not logged, so analytics and knowledge gaps ignored all
  agent traffic.
- When the reranker failed, queries returned all 3 × `top_k` candidates; they
  now return `top_k` in retrieval order, and the degraded result is not cached.
- Concurrent REST queries on one folder could run with each other's `top_k` /
  cutoff: the cached per-folder engine was reconfigured per request. Settings
  are now passed with each call.
- Parent chunks crowded leaves out of BM25: they were filtered in Python after
  the SQL `LIMIT`, so a query could get almost no keyword hits.
- `rag.retrieval.default_sparse_top_k` (and the REST `sparse_top_k`) had no
  effect; it now sets the BM25 depth.
- The `openai` embedding and LLM providers ignored `base_url`, so an
  OpenAI-compatible cloud had to be configured as `vllm`; it is honoured now, and
  `openai-compatible` is a provider of its own.
- Chunk token counting never imports transformers (and with it torch) under the
  cloud profile; a tokenizer directory without `tokenizer.json` is skipped for the
  bundled tokenizer there.
- The "Whisper weights not found" startup line no longer appears when local
  Whisper is not the configured speech-to-text provider.
- Retrying a file's indexing checked folder ownership but not that the file was
  in that folder.
- The chunk viewer no longer reads a file name from outside the folder.
- Eval reports, question sets and history are keyed by folder id: two owners'
  same-named folders used to share (and could read) each other's results.
- Small chunks from different sections were merged and labelled with the first
  piece's heading, so paragraphs carried the wrong section.
- Every chunk past character ~60,000 of a long document got a contextual prefix
  written from the start of the document.
- The contextual-retrieval prompt hard-coded Chinese examples and produced
  Chinese prefixes for English documents. Simplified characters that drift into
  prefixes of Traditional documents are converted, and zero-width characters
  are stripped from all indexed text (they split keyword tokens).
- docling stage errors, CUDA out-of-memory included, silently dropped pages
  (the result was `PARTIAL_SUCCESS` and nothing raised). The result status is
  now checked; an OOM releases the GPU cache and retries with a smaller stage
  batch (4 → 2 → 1), other partial results are retried once, and pages still
  missing are reported on the file.
- `rag.docling.ocr_enabled: false` had no effect (it set an environment variable
  docling never reads); `rag.asr.enabled: false` still transcribed audio through
  docling's whisper. Both switches now work, and `/v1/ocr/general` /
  `/v1/transcriptions` return 503 when switched off.
- With OpenAI or Azure embeddings every docling-parsed file failed on a fresh
  clone (the chunk tokenizer name was `None`); token counting never downloads a
  tokenizer at runtime now.
- UTF-8 HTML files without a `<meta charset>` were decoded with a guessed
  legacy codepage (short Chinese pages came out as mojibake); undeclared UTF-8
  HTML is now marked as UTF-8 before parsing.
- Re-indexing a file left a window with no chunks, and new rows had no
  full-text vector until a separate CKIP pass ran (and none at all if it failed).

### Removed
- The inherited `docs/testing/` document set, `docs/integrate-existing-api.md`,
  `docs/ENGINEERING_BACKLOG.md` and the `web/retrieval_terminal_concept.html`
  mock-up.
- **The legacy single-file console** (`/admin-classic`, `web/admin_console.html`
  and its loader `src/api/router/admin_page_html.py`). The React console at
  `/admin` is the only console.

## [1.1.0] — 2026-09-18

### Added
- **Streaming answers (SSE)** in the Search Playground — the generated answer now
  streams token by token instead of blocking until the final token.
- **Multi-modal retrieval** — Docling-parsed tables are surfaced in retrieval
  results and rendered as real tables; the MCP `search` tool now includes
  `content_type` (`table`/`picture`) so an agent knows a hit is a table.
- **Evaluation depth** — LLM-graded answer quality (faithfulness + relevance) and
  a persisted baseline history / trend, plus stale-set auto-regeneration with
  `regenerate_reason` / `stale_dropped` notices.
- **One-click Rebuild-FTS** — re-segments existing chunks with CKIP and rebuilds
  only the keyword-search vector (no re-embedding), with an explanatory tooltip.
- **React admin console** as the front door (root redirects to `/admin`), a
  Settings **scrollspy**, an accessibility pass (keyboard-operable rows/tiles,
  labelled inputs, visible focus), themed floating tooltips, and frontend tests +
  CI.

### Fixed
- **Evaluation** — bound `n`/`k` on the run endpoint (guards a runaway/DoS run);
  never write an all-zero run to baseline history; compare the baseline delta
  against the *same* retrieval mode; keep a failed run's error visible;
  regenerate when a cached eval set is heavily stale.
- **Multi-modal** — the triplet-table parser no longer drops cells (float row
  labels, decimals, the final cell); rendered tables are no longer clamped into a
  tiny scroll box.
- **Search** — abort the SSE stream on navigation/unmount; fix SSE frame
  serialization and surface error frames.
- **Health** — the reranker check falls back to `/v1/models`, so a vLLM reranker
  no longer shows a misleading `HTTP 404`.
- **Console** — restart the file poll after upload/reindex (status refreshes
  without a manual reload); drop a stale files response after switching folders;
  retry instead of freezing on a transient load failure; format dates/numbers in
  en-US; keep the Status column stable during indexing; keep primary button labels
  on one line; fix uploads that silently did nothing; reject foreign-service tokens
  on folder create.
- **Ops** — disable the server's own core dumps by default; forward `force=`
  through the single-file indexing path.

### Notes
- The admin console is intentionally **English-only** (an i18n pass was added and
  then reverted during this cycle).

## [1.0.0]

- Initial release: Agentic RAG MCP server — hierarchical chunking + auto-merge,
  hybrid vector + BM25/CKIP retrieval, cross-encoder rerank, contextual retrieval,
  pgvector storage, per-token (`jti`) folder ownership, and the first React admin
  console.

[Unreleased]: https://github.com/xianhong1208/folio-rag/compare/v1.4.2...dev
[1.4.2]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.4.2
[1.4.1]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.4.1
[1.4.0]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.4.0
[1.3.0]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.3.0
[1.2.0]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.2.0
[1.1.0]: https://github.com/xianhong1208/folio-rag/releases/tag/v1.1.0
