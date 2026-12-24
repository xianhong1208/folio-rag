# Authentication, folder ownership, revocation and tool approvals

[繁體中文](auth.zh-TW.md)

## Folder ownership

A folder belongs to a **person** — the MCP Gate user its token was issued to — not to one token. The owner key is the token's `sub` claim, stored as `sub:<sub>` (`Folders.user_token`; files live under `storage/sub_<sub>/<folder>/`). What MCP Gate puts in `sub`:

| Token | `sub` | Who sees the folders |
|-------|-------|----------------------|
| Personal access token | the user's id | every PAT and OAuth sign-in of that user |
| OAuth access token (authorization code, refresh) | the same user id | the same — a new access token every 15 minutes keeps its folders |
| `client_credentials` token | the client's own `client_id` | that client only (a machine identity, never a user) |

A token without a `sub` cannot own folders: REST answers 401, an MCP tool call returns `unauthorized`, the tool list shows no folder tools, and the console refuses the sign-in (`missing_sub`). With `auth.enabled: false` (dev mode) nothing changes: console folders are owned by `console`.

Revoking a token in MCP Gate stops that token, not the folders: they belong to the person and stay reachable with their other tokens. To take folders away from someone, delete them or disable the user in MCP Gate.

**Folders from before 1.4.1** were keyed on the creating token's `jti`. They are not migrated in bulk — nothing on the Folio side says which person a `jti` belonged to. Instead, the first verified request with such a token (REST, `/mcp` tool list or call, console sign-in or session) moves every folder that token owns to its `sub`: the rows, the storage directory and the files' stored paths, and the `Folio_<folder>` tools, in one transaction, exactly once. Concurrent requests are serialised per user (an in-process lock plus a PostgreSQL advisory lock, with the rows locked `FOR UPDATE`), so nothing is moved twice or half-moved. If the user already has a folder of that name (two of their PATs each had a `docs`), the moved one gets the next free name — `docs-2`, `docs-3`, … — and the settings **Audit Log** records the rename; two folders are never merged. Folders whose token is never used again (revoked or expired) stay where they are; admins see how many are left on the Overview (`legacy_owned_folders` in `GET /api/admin/overview`).

## Token revocation

Folio verifies MCP Gate tokens offline, so by default a token revoked in MCP Gate keeps working here until it expires — and a PAT can live up to a year. Enable the **revocation feed** and Folio polls MCP Gate's `POST /oauth/revoked` in the background (every `poll_interval_sec`, with jitter and error backoff), keeps the revoked-but-unexpired `jti`s in memory, and rejects them everywhere: `/mcp` (401 `invalid_token`), the REST API (401), console sign-in, and every request of an existing console session (the session ends with 401 `token_revoked`). A revocation takes effect within about one poll interval.

| Setting | Default | Purpose |
|---------|---------|---------|
| `auth.revocation.enabled` | `false` (`FOLIO_REVOCATION_ENABLED`) | Turn the feed on. Off = the old behaviour, nothing is polled. |
| `auth.revocation.client_id` | `${FOLIO_REVOCATION_CLIENT_ID}` | The resource-server client registered in MCP Gate (below). |
| `auth.revocation.client_secret` | `${FOLIO_REVOCATION_CLIENT_SECRET}` | Its secret. **Must** be an `${ENV_VAR}` reference — a literal value refuses to start. |
| `auth.revocation.poll_interval_sec` | `30` | How often the feed is polled (5–3600). |
| `auth.revocation.fail_mode` | `open` | When MCP Gate is unreachable: `open` keeps accepting tokens and logs loudly; `closed` rejects every token (401 on `/mcp` and REST, 503 in the console) once no poll has succeeded for `stale_after_intervals` × `poll_interval_sec`, and until the first poll after startup succeeds. |
| `auth.revocation.stale_after_intervals` | `4` | When the list counts as stale (`/health/detailed` reports `degraded`; `closed` starts rejecting). |

The first poll fetches the whole list; later polls ask only for revocations since the previous one (with a 30 s overlap), and a full fetch repeats every hour. Entries are dropped once the token would have expired anyway. Startup logs whether the feed is enabled, and `GET /health/detailed` shows it under `checks.revocation` (`last_success`, `revoked_count`, `consecutive_failures`, `last_error`, `stale`).

**Setting it up** (once per deployment):

1. **Register a confidential client in MCP Gate.** Console → *OAuth Clients* → *Register trusted client*. Name it e.g. `Folio revocation feed`; leave *Redirect URIs* empty; under *Grant types* select only `client_credentials`; *Token endpoint authentication*: **Client secret (POST body)** (HTTP Basic works too — MCP Gate accepts either); *Resource server for*: **Folio**. Register, then copy the `client_id` (`mcpc_…`) and the client secret — the secret is shown once.
2. **Bind it to Folio** — already done if you picked *Resource server for* in step 1. Otherwise, on the client's row click the server icon (*Resource server…*), choose the Folio service and *Save*; or call `PUT /api/oauth/clients/<client_id>/resource-server` with `{"service_id": "<Folio service id>"}` as a console admin. The row then reads *Resource server for Folio*. The feed lists only tokens whose audience is that service's audience, so it must equal Folio's `auth.audience`.
3. **Give Folio the credentials** in its environment (or `.env`), then restart:
   ```bash
   FOLIO_REVOCATION_ENABLED=true
   FOLIO_REVOCATION_CLIENT_ID=mcpc_...
   FOLIO_REVOCATION_CLIENT_SECRET=...
   ```
   (`config/auth.yaml` reads these three variables; `.env.example` lists them.)
4. **Check it.** The startup log says `MCP Gate revocation feed: ENABLED …`; `curl -s localhost:5039/health/detailed | jq .checks.revocation` shows a recent `last_success`. Revoke a test PAT in MCP Gate; within `poll_interval_sec` a request with it gets 401. A `HTTP 401: invalid_client` in `last_error` means wrong credentials; `HTTP 403: unauthorized_client` means the client is not bound to a server.

## Tool approvals and access rules

*Needs MCP Gate 1.6. Off by default.* With `auth.tool_policy` on, Folio enforces on `/mcp` what an admin sets in the MCP Gate console for the Folio service: only **approved** tool definitions are listed and callable, the service's **access rules** (deny, or "only these tools", for a personal access token, an OAuth client, a user or a group) apply to each token, and a call to a tool that needs a scope the token lacks gets **HTTP 403** `insufficient_scope` (a step-up challenge: clients that support it ask the user for the scope and retry; the others show a message naming the scope). It is MCP Gate's own middleware (`MCPGateToolPinning` and `MCPGateScopeGate` from MCP Gate's `examples/mcp_gate_hooks.py`, vendored unchanged in `src/fastmcp_tools/mcp_gate_hooks.py`); MCP Gate's [Tool approvals on the server](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-approvals-on-the-server), [Tool access rules](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-access-rules) and [Step-up](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#step-up) describe the behaviour in full.

| Setting | Default | Purpose |
|---------|---------|---------|
| `auth.tool_policy.enabled` | `false` (`FOLIO_TOOL_POLICY_ENABLED`) | Turn it on. Off = nothing is polled and every tool is listed to every token, as before. |
| `auth.tool_policy.poll_interval_sec` | `15` | How often `POST /oauth/policy` is read (5–3600): an approval or a rule takes effect within about this long. |
| `auth.tool_policy.fail_mode` | `closed` | Until a first policy arrives (MCP Gate unreachable at startup and no cache): `closed` hides every tool, `open` lists them all. |

It reads the policy with the **revocation feed's client** (`auth.revocation.client_id` / `client_secret`, the resource-server client bound to Folio, see [Token revocation](#token-revocation)); MCP Gate serves the policy to that same client, so nothing new is registered. Turning it on without those credentials, or with a literal secret, stops the server at startup. The last policy received is kept in `storage/.mcp_gate_policy.json` (mode 600; approved hashes and rules, no secret), so a restart while MCP Gate is down keeps enforcing it. Startup logs `MCP Gate tool approvals and access rules: ENABLED …`, and `GET /health/detailed` shows `checks.tool_policy` (`state`: `feed`, `cache`, `open` or `closed`; `closed` reports `degraded`).

**Folder tools are approved and ruled as one tool, `Folio.folder`.** Folio lists a `Folio_<folder>` tool for each of the caller's folders and puts the caller's own folder notes in its description (`folio_find` gets the caller's tags and metadata keys). Pinned as listed, every new folder would wait for an admin, the same tool would have a different hash for each person, and folder names and notes would be sent to MCP Gate. So Folio pins what its code defines: every folder tool counts as `Folio.folder` (the folder tool with the folder left out), and every other tool by its definition before any per-person text is added. One approval covers every folder, and an upgrade that changes the folder tool's parameters or text hides all folder tools until the new definition is approved. In MCP Gate, a rule or a bundle that names `Folio.folder` applies to every folder tool; which folders a person has is still decided by Folio (folders belong to the token's `sub`). MCP Gate's own requests (*Refresh from server*, the scanner, *Inspect as*) are shown exactly that list, so the console never records a folder name.

**Tool call reports and quotas (MCP Gate 1.7).** With `auth.tool_policy` on, Folio also runs MCP Gate's `MCPGateToolAudit` (first in the middleware chain) and enforces the service's quotas. Every call to `/mcp` is reported in the background, every 10 seconds, to `POST /oauth/calls` with the same client: the tool, the token id, the outcome (`ok`, `error`, `denied` with a reason such as `not_approved`, `missing_scope` or `quota_exceeded`, `not_found`) and the duration; never arguments, results or error messages. MCP Gate shows them under *Tool calls*. A folder tool is reported as `Folio.folder`, the same rule as for approvals, so no folder name reaches MCP Gate; a call to a `Folio_…` name that is not a folder (a folder deleted during the call, a guessed name) is reported as `Folio.folder` too. A quota set on `Folio.folder` (*Access* tab, *Quotas*) counts the calls of every folder tool together; a quota on `folio_find` counts only `folio_find`. A refused call gets an error that says when to try again. MCP Gate only accepts a quota on a tool it already knows, so set the `Folio.folder` quota after Folio's first tool report. Calls not sent yet are kept in memory (up to 10,000) and sent when Folio stops; a crash loses at most the last 10 seconds. An MCP Gate older than 1.7 has no `/oauth/calls`: Folio logs `MCP Gate at … does not take tool call reports (older than 1.7)` once, tries again every 5 minutes, and calls are not affected. See MCP Gate's [Quotas](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#quotas) and [Tool call reports](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-call-reports).

**Setting it up:**

1. Set up the [revocation feed](#token-revocation) client first (steps 1–2 there). The feed itself may stay off.
2. Add `FOLIO_TOOL_POLICY_ENABLED=true` to `.env` and restart Folio.
3. In MCP Gate, open the Folio service: *Tool approvals* reads *enforced by the server* and **Access rules enforced**, and the tools tab lists `folio_find` and `Folio.folder` as pending (Folio reports them on its first request). Approve them (*Approve all*); clients see the tools within one poll. Until then a client sees no tools.
4. Optionally, on the *Access* tab, put tools into bundles (scopes) and add rules. A personal access token without the scope gets the 403 and a message to issue a new token with it.
