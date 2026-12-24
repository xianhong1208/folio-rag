# 驗證、資料夾歸屬、撤銷與工具核准

[English](auth.md)

## 資料夾歸屬

資料夾屬於**一個人** —— 也就是 token 所發給的那位 MCP Gate 使用者 —— 而不是某一把 token。擁有者 key 是 token 的 `sub` claim,存成 `sub:<sub>`(`Folders.user_token`;檔案放在 `storage/sub_<sub>/<folder>/`)。MCP Gate 在 `sub` 放的是:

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
