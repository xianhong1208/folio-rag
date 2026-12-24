# 登入、資料夾歸屬、撤銷與工具核准

[English](auth.md)

## 登入方式

`auth.enabled: true` 時,Folio 用下面一種或兩種方式檢查 `/mcp`、REST API 與主控台的每個呼叫者：

| 方式 | 設定 | 適合誰 | 資料夾擁有者 | 管理員 |
|---|---|---|---|---|
| **OAuth 2.1 / OIDC issuer 的 access token**:MCP Gate、Keycloak、Microsoft Entra ID、Auth0、Authentik 等 | `auth.issuer`(`MCP_GATE_URL`)、`auth.audience`(`FOLIO_AUDIENCE`) | 多人，以及用 OAuth 登入的 MCP 用戶端 | 那個人:`sub:<sub>` | `rag:admin` scope,或你指定的角色、群組 claim |
| **API key** | `FOLIO_API_KEYS` | 一個人或一支程式，不必架 OAuth 伺服器 | 那把 key:`key:<名稱>` | 一律是 |

兩種可以同時開(例如人用 Keycloak 登入，備份程式用一把 key):Bearer 值等於某把設定的 key,就當成那把 key;其他的都當成 issuer 發的 token 檢查。只用 API key 時設 `MCP_GATE_URL=`(空值)。兩種都沒有，Folio 不會啟動。`auth.enabled: false` 則不需登入，每個人都是管理員。

MCP Gate 只是其中一種 issuer。[撤銷清單](#token-撤銷)與[工具核准、存取規則與配額](#工具核准與存取規則)只有 MCP Gate 提供;用其他 issuer 時這兩項保持關閉。

### OIDC 或 OAuth 2.1 issuer

- **Issuer。** `auth.issuer` 是 issuer 網址，要和 token 的 `iss` claim 一字不差:MCP Gate 是 `http://localhost:4568`,Keycloak 是 `https://sso.example.com/realms/<realm>`,Entra ID 是 `https://login.microsoftonline.com/<tenant id>/v2.0`,Auth0 是 `https://<tenant>.auth0.com/`(token 的 `iss` 結尾有沒有 `/` 都接受)。環境變數名稱仍是 `MCP_GATE_URL`。
- **簽章金鑰。** Folio 讀 `{issuer}/.well-known/openid-configuration`,從其中的 `jwks_uri` 取金鑰;issuer 沒有這份文件時(較舊的 MCP Gate),改用 `{issuer}/.well-known/jwks.json`。金鑰在收到第一個 token 時才查，不在啟動時查，所以 Folio 可以比 issuer 先啟動。設了 `auth.internal_url` 時兩者都從那裡取，而落在公開 issuer 網址底下的 `jwks_uri` 也改從內部網址取。
- **演算法。** `auth.algorithms` 列出接受的簽章演算法，預設 `[RS256, ES256]`。只能用非對稱演算法(RS、PS、ES);`none` 與 HS256/384/512 會讓啟動失敗。
- **Audience。** token 的 `aud` 必須包含 `auth.audience`(預設是 Folio 的 MCP 網址),發給其他服務的 token 會得到 401 `wrong_audience`。多數供應商要另外設定:Keycloak 要加 audience mapper(見下方),Entra ID 要為 Folio 建一個 app registration 並設定 Application ID URI,Auth0 要建一個 identifier 等於 Folio audience 的 API。
- **Subject。** 資料夾屬於 token 的 `sub`。`sub` 只在同一個 issuer 裡唯一：換 issuer(例如從 MCP Gate 換到 Keycloak)後，每個人看到的資料夾清單都是空的。要搬資料夾請用 [`export-folder` / `import-folder --owner`](backup.zh-TW.md)。
- **不透明(opaque)token 不能用。** Folio 離線驗證 token,所以 token 必須是 JWT。Google 的 access token 是不透明的，不能當 `/mcp` 的 issuer;請透過 Keycloak、Auth0 這類會發 JWT 的供應商接 Google。
- **自建 CA。** issuer 走 HTTPS 且用自己的 CA 時，把 `SSL_CERT_FILE` 指向含有該 CA 的憑證檔。
- **MCP 用戶端。** `/.well-known/oauth-protected-resource/mcp` 會寫出 issuer,支援 MCP 授權規格的用戶端自己就找得到登入頁。issuer 要讓用戶端能註冊(dynamic client registration 或 client ID metadata document),不然就要替它先註冊好 client。MCP Gate 兩種都支援;Keycloak 請看它的 client registration policies。

### 用角色或群組給管理權限

`rag:admin`(`auth.console.admin_scope`)可以修改主控台的全域設定。多數身分供應商用角色或群組表達權限，要改用它們給管理權限，設定：

```yaml
# config/auth.yaml
auth:
  console:
    admin_claim: realm_access.roles     # 角色在 token 裡的位置
    admin_values: [folio-admin]         # 有其中任何一個就是管理員
```

`admin_claim` 是 token claims 裡的路徑：用點往下一層(`realm_access.roles`、`resource_access.folio.roles`);如果有某個 claim 的名稱剛好就是整條路徑，先讀它(Auth0 的 `https://example.com/roles`)。值可以是清單(含有 `admin_values` 任一個就是管理員)或字串(等於其中一個就是)。常見路徑:Keycloak realm role 是 `realm_access.roles`,Keycloak client role 是 `resource_access.<client>.roles`,Entra ID app role 是 `roles`,群組是 `groups`。scope 照樣有效。沒設 `admin_claim` 時只看 scope;設了 `admin_claim` 卻沒有 `admin_values`,啟動會失敗。檢查在主控台登入時進行,session 會記住結果。

### API key

```bash
# .env(只從環境變數讀：寫在設定檔裡的 key 不會被讀取)
FOLIO_API_KEYS=ops:3pT0yH...,ci-backup:Qm8xVr...
```

- 每一筆是 `<名稱>:<key>`,用逗號分隔。名稱是 1 到 64 個英文字母、數字、`_` 或 `-`;key 至少 32 個字元，不含空白與逗號。可以用 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 產生。格式不對會讓啟動失敗，訊息只寫是哪一筆，不會印出 key。
- **每把 key 都是管理員。** 和其他人一樣只碰得到自己的資料夾：它建立的資料夾擁有者是 `key:<名稱>`,存在 `storage/key_<名稱>/`。兩把 key 看不到彼此的資料夾，名為 `ops` 的 key 也不是 `sub` 為 `ops` 的那個人。
- 在 `/mcp` 與 REST API 把 key 當 Bearer token 用(`Authorization: Bearer <key>`,例如 `claude mcp add --transport http folio http://127.0.0.1:5039/mcp --header "Authorization: Bearer <key>"`),或貼到主控台的登入頁。
- key 沒有到期時間，也沒有撤銷清單：要停用就從 `FOLIO_API_KEYS` 拿掉並重新啟動。用某把 key 登入的主控台 session,在那把 key 被拿掉或換掉時就會失效。key 用固定時間比對，不寫進 log、不回傳;log 裡只會出現 `key:<名稱>`。
- 只用 API key 時,Folio 不會寫出任何授權伺服器，支援 OAuth 的用戶端不會跳出登入，要自己帶 header。

### Keycloak

1. **為 Folio 建 client。** 在你的 realm 裡 *Clients → Create client*:client ID `folio`,OpenID Connect。依需要開啟流程(人與 MCP 用戶端用 *Standard flow*;程式用 *Service accounts*)。
2. **加 audience mapper。** 沒有它,Keycloak 的 access token 只會帶 `aud: account`,Folio 會回 401 `wrong_audience`。*Clients → folio → Client scopes → folio-dedicated → Configure a new mapper → Audience*:*Included Custom Audience* 填 Folio 的 audience(`FOLIO_AUDIENCE`,例如 `https://folio.example.com/mcp`),打開 *Add to access token*。
3. **管理員角色。** *Realm roles → Create role* 建 `folio-admin`,指派給要當管理員的人(或 service account)。
4. **Folio:**
   ```bash
   # .env
   MCP_GATE_URL=https://sso.example.com/realms/<realm>
   FOLIO_AUDIENCE=https://folio.example.com/mcp
   ```
   並在 `config/auth.yaml` 設 `auth.console.admin_claim: realm_access.roles` 與 `admin_values: [folio-admin]`。
5. **確認。** 取得 token(service account 用 `curl -d grant_type=client_credentials -d client_id=folio -d client_secret=... https://sso.example.com/realms/<realm>/protocol/openid-connect/token`),`curl -H "Authorization: Bearer <access_token>" http://127.0.0.1:5039/api/folders/` 應回 200;把 token 貼到主控台登入頁，有指派角色時會顯示 *admin*。Keycloak 預設用 RS256 簽章,ES256 也可以。

## 資料夾歸屬

資料夾屬於**一個人** —— 也就是 token 所發給的那位使用者 —— 而不是某一把 token。擁有者 key 是 token 的 `sub` claim,存成 `sub:<sub>`(`Folders.user_token`;檔案放在 `storage/sub_<sub>/<folder>/`)。用 [API key](#api-key) 建立的資料夾屬於那把 key,`key:<名稱>`。MCP Gate 在 `sub` 放的是:

| Token | `sub` | 誰看得到這些資料夾 |
|-------|-------|--------------------|
| Personal access token | 使用者的 id | 該使用者的每一把 PAT 與每一次 OAuth 登入 |
| OAuth access token(authorization code、refresh) | 同一個使用者 id | 同上 —— 每 15 分鐘換一把新的 access token,資料夾仍在 |
| `client_credentials` token | 該 client 自己的 `client_id` | 只有那個 client(機器身分,不是使用者) |

沒有 `sub` 的 token 不能擁有資料夾:REST 回 401,MCP 工具呼叫回 `unauthorized`,工具清單不顯示任何資料夾工具,主控台拒絕登入(`missing_sub`)。`auth.enabled: false`(開發模式)維持不變:主控台的資料夾擁有者是 `console`。

在 MCP Gate 撤銷一把 token,停用的是那把 token,而不是資料夾:資料夾屬於那個人,用他的其他 token 仍然存取得到。要讓某人失去資料夾,請刪除資料夾,或在 MCP Gate 停用該使用者。

**1.4.1 之前的資料夾**以建立它的 token 的 `jti` 為 key。它們不會被整批遷移 —— Folio 這邊沒有任何資料能說明某個 `jti` 屬於哪個人。改成:帶著這種 token 的第一個通過驗證的請求(REST、`/mcp` 工具清單或呼叫、主控台登入或 session)會把該 token 擁有的所有資料夾移到它的 `sub` 名下:資料列、儲存目錄與檔案記錄的路徑、`Folio_<folder>` 工具,在同一個交易內完成,而且只做一次。同一使用者的並行請求會被序列化(行程內鎖加上 PostgreSQL advisory lock,資料列以 `FOR UPDATE` 鎖定),所以不會重複搬移,也不會只搬一半。如果使用者已經有同名資料夾(他的兩把 PAT 各有一個 `docs`),被移過來的那個會改用下一個可用名稱 —— `docs-2`、`docs-3`…… —— 並在設定 **Audit Log** 記下這次改名;兩個資料夾絕不會合併。token 再也沒被使用的資料夾(已撤銷或過期)會留在原處;管理者可在 Overview 看到還剩多少(`GET /api/admin/overview` 的 `legacy_owned_folders`)。

## Token 撤銷

Folio 以離線方式驗證 MCP Gate 的 token,因此預設情況下,在 MCP Gate 撤銷的 token 在這裡會一直有效到過期為止——而 PAT 最長可活一年。啟用 **revocation feed** 後,Folio 會在背景輪詢 MCP Gate 的 `POST /oauth/revoked`(每 `poll_interval_sec` 秒,帶 jitter 與錯誤退避),在記憶體保存「已撤銷但尚未過期」的 `jti`,並在所有路徑拒絕它們:`/mcp`(401 `invalid_token`)、REST API(401)、主控台登入,以及既有主控台 session 的每一個請求(session 以 401 `token_revoked` 結束)。撤銷約在一個輪詢間隔內生效。

| 設定 | 預設 | 用途 |
|------|------|------|
| `auth.revocation.enabled` | `false`(`FOLIO_REVOCATION_ENABLED`) | 開啟 feed。關閉 = 舊行為,不輪詢。 |
| `auth.revocation.client_id` | `${FOLIO_REVOCATION_CLIENT_ID}` | 在 MCP Gate 註冊的 resource-server client(見下方)。 |
| `auth.revocation.client_secret` | `${FOLIO_REVOCATION_CLIENT_SECRET}` | 它的 secret。**必須**是 `${ENV_VAR}` 參照——寫成字面值會拒絕啟動。 |
| `auth.revocation.poll_interval_sec` | `30` | 輪詢頻率(5–3600 秒)。 |
| `auth.revocation.fail_mode` | `open` | MCP Gate 連不上時:`open` 繼續接受 token 並大聲記錄;`closed` 在連續 `stale_after_intervals` × `poll_interval_sec` 沒有成功輪詢後拒絕所有 token(`/mcp` 與 REST 回 401,主控台回 503),啟動後第一次輪詢成功前也一樣。 |
| `auth.revocation.stale_after_intervals` | `4` | 清單何時算過期(`/health/detailed` 顯示 `degraded`;`closed` 開始拒絕)。 |

第一次輪詢抓完整清單;之後只問上次以來的撤銷(重疊 30 秒),每小時再完整抓一次。token 本來就會過期之後,項目即被移除。啟動時會記錄 feed 是否啟用,`GET /health/detailed` 的 `checks.revocation` 會顯示 `last_success`、`revoked_count`、`consecutive_failures`、`last_error`、`stale`。

**設定步驟**(每個部署做一次):

1. **在 MCP Gate 註冊 confidential client。** 主控台 → *OAuth Clients* → *Register trusted client*。名稱例如 `Folio revocation feed`;*Redirect URIs* 留空;*Grant types* 只選 `client_credentials`;*Token endpoint authentication*:**Client secret (POST body)**(HTTP Basic 也可以,MCP Gate 兩者都接受);*Resource server for*:**Folio**。註冊後複製 `client_id`(`mcpc_…`)與 client secret——secret 只顯示一次。
2. **綁定到 Folio**——若步驟 1 已選 *Resource server for* 就已完成。否則在該 client 那一列點伺服器圖示(*Resource server…*),選 Folio 服務後 *Save*;或以主控台管理員呼叫 `PUT /api/oauth/clients/<client_id>/resource-server`,body `{"service_id": "<Folio service id>"}`。該列會顯示 *Resource server for Folio*。feed 只列出 audience 等於該服務 audience 的 token,所以它必須等於 Folio 的 `auth.audience`。
3. **把憑證交給 Folio**(環境變數或 `.env`),然後重啟:
   ```bash
   FOLIO_REVOCATION_ENABLED=true
   FOLIO_REVOCATION_CLIENT_ID=mcpc_...
   FOLIO_REVOCATION_CLIENT_SECRET=...
   ```
   (`config/auth.yaml` 會讀這三個變數;`.env.example` 有列出。)
4. **確認。** 啟動 log 會出現 `MCP Gate revocation feed: ENABLED …`;`curl -s localhost:5039/health/detailed | jq .checks.revocation` 會看到最近的 `last_success`。在 MCP Gate 撤銷一個測試 PAT,`poll_interval_sec` 內用它發請求會得到 401。`last_error` 出現 `HTTP 401: invalid_client` 表示憑證錯誤;`HTTP 403: unauthorized_client` 表示 client 尚未綁定伺服器。

## 工具核准與存取規則

*需要 MCP Gate 1.6。預設關閉。* 開啟 `auth.tool_policy` 後，Folio 會在 `/mcp` 上執行管理員在 MCP Gate 主控台為 Folio 服務設定的內容：只有**已核准**的工具定義會被列出、可以呼叫；服務的**存取規則**（針對 personal access token、OAuth client、使用者或群組的「拒絕」或「只允許這些工具」）套用到每一把 token；呼叫需要 scope、但 token 沒有該 scope 的工具，會得到 **HTTP 403** `insufficient_scope`（step-up 挑戰：支援的用戶端會請使用者授權該 scope 後重試，其他用戶端則顯示一段寫明 scope 的訊息）。這是 MCP Gate 自己的 middleware（MCP Gate `examples/mcp_gate_hooks.py` 裡的 `MCPGateToolPinning` 與 `MCPGateScopeGate`，原封不動放在 `src/fastmcp_tools/mcp_gate_hooks.py`）；完整行為見 MCP Gate 的 [Tool approvals on the server](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-approvals-on-the-server)、[Tool access rules](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-access-rules) 與 [Step-up](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#step-up)。

| 設定 | 預設 | 用途 |
|------|------|------|
| `auth.tool_policy.enabled` | `false`（`FOLIO_TOOL_POLICY_ENABLED`） | 開啟。關閉 = 不輪詢，每把 token 都看得到所有工具，跟以前一樣。 |
| `auth.tool_policy.poll_interval_sec` | `15` | 讀取 `POST /oauth/policy` 的頻率（5–3600 秒）：核准或規則大約在這段時間內生效。 |
| `auth.tool_policy.fail_mode` | `closed` | 還沒收到第一份政策時（啟動時連不上 MCP Gate，也沒有快取）：`closed` 隱藏所有工具，`open` 全部列出。 |

政策是用 **revocation feed 的 client**（`auth.revocation.client_id` / `client_secret`，也就是綁定到 Folio 的 resource-server client，見 [Token 撤銷](#token-撤銷)）讀取的；MCP Gate 會把政策提供給同一個 client，所以不用另外註冊。開啟了卻沒有這組憑證，或 secret 寫成字面值，伺服器會在啟動時停下。最後收到的政策存在 `storage/.mcp_gate_policy.json`（權限 600；只有已核准的雜湊值與規則，沒有 secret），所以 MCP Gate 停機時重啟 Folio，仍會照它執行。啟動 log 會出現 `MCP Gate tool approvals and access rules: ENABLED …`，`GET /health/detailed` 的 `checks.tool_policy` 會顯示 `state`（`feed`、`cache`、`open` 或 `closed`；`closed` 時回報 `degraded`）。

**資料夾工具以同一個工具 `Folio.folder` 核准與套用規則。** Folio 會為呼叫者的每個資料夾列出一個 `Folio_<資料夾>` 工具，並把呼叫者自己的資料夾說明寫進工具描述（`folio_find` 則帶有呼叫者的標籤與 metadata 鍵）。如果照列出的樣子釘選，每新增一個資料夾都要等管理員核准，同一個工具對每個人的雜湊值都不同，資料夾名稱與說明也會送到 MCP Gate。所以 Folio 釘選的是程式碼定義的內容：每個資料夾工具都算成 `Folio.folder`（拿掉資料夾本身的資料夾工具），其他工具則以加上個人文字之前的定義計算。核准一次就涵蓋所有資料夾；升級若改了資料夾工具的參數或說明，所有資料夾工具會先隱藏，直到新定義被核准。在 MCP Gate 裡，寫著 `Folio.folder` 的規則或 bundle 會套用到每個資料夾工具；一個人有哪些資料夾，仍由 Folio 決定（資料夾屬於 token 的 `sub`）。MCP Gate 自己的請求（*Refresh from server*、掃描、*Inspect as*）看到的就是這份清單，所以主控台不會記下任何資料夾名稱。

**工具呼叫紀錄與配額（MCP Gate 1.7）。** 開啟 `auth.tool_policy` 後，Folio 也會執行 MCP Gate 的 `MCPGateToolAudit`（放在 middleware 最前面），並套用服務的配額。`/mcp` 上的每次呼叫都會在背景、每 10 秒一批，用同一個 client 回報到 `POST /oauth/calls`：工具、token id、結果（`ok`、`error`、帶原因的 `denied`，例如 `not_approved`、`missing_scope`、`quota_exceeded`，以及 `not_found`）與耗時；參數、結果和錯誤訊息一律不送。MCP Gate 在 *Tool calls* 頁面顯示這些紀錄。資料夾工具一律回報成 `Folio.folder`，和核准用同一條規則，所以資料夾名稱不會送到 MCP Gate；呼叫一個不是資料夾的 `Folio_…` 名稱（呼叫途中被刪掉的資料夾、猜的名稱）也回報成 `Folio.folder`。設在 `Folio.folder` 的配額（*Access* 分頁的 *Quotas*）把所有資料夾工具的呼叫合併計算；設在 `folio_find` 的配額只算 `folio_find`。超過配額的呼叫會收到錯誤，寫明多久後可以再試。MCP Gate 只接受它已經知道的工具的配額，所以 `Folio.folder` 的配額要在 Folio 第一次回報工具之後再設。還沒送出的呼叫留在記憶體（最多 10,000 筆），Folio 停止時送出；當機最多遺失最後 10 秒。比 1.7 舊的 MCP Gate 沒有 `/oauth/calls`：Folio 只記一次 `MCP Gate at … does not take tool call reports (older than 1.7)`，每 5 分鐘再試一次，呼叫不受影響。詳見 MCP Gate 的 [Quotas](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#quotas) 與 [Tool call reports](https://github.com/xianhong1208/MCP_Gate/blob/dev/docs/reference.md#tool-call-reports)。

**設定步驟：**

1. 先設定好 [revocation feed](#token-撤銷) 的 client（該節的步驟 1–2）。feed 本身可以維持關閉。
2. 在 `.env` 加上 `FOLIO_TOOL_POLICY_ENABLED=true`，重新啟動 Folio。
3. 在 MCP Gate 打開 Folio 服務：*Tool approvals* 顯示 *enforced by the server* 與 **Access rules enforced**，工具分頁會把 `folio_find` 和 `Folio.folder` 列為待核准（Folio 在第一個請求時就會回報）。核准它們（*Approve all*）後，用戶端在一次輪詢內就看得到工具；在那之前用戶端看不到任何工具。
4. 需要的話，在 *Access* 分頁把工具放進 bundle（scope）並加上規則。沒有該 scope 的 personal access token 會收到 403，以及「請發一把帶有這個 scope 的新 token」的訊息。
