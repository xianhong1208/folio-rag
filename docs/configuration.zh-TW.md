# 設定

[English](configuration.md)

設定分成 `config/` 底下的六個檔案,啟動時合併成一份設定。機密與每台機器各自不同的值從環境變數讀,通常寫在
`.env`。檔案裡只用 `${VAR:-預設值}` 參照它們,所以 `config/` 底下每個檔案都不含機密,可以放心 commit。

| 檔案 | 內容 |
|---|---|
| `config/database.yaml` | `database`:連線、連線池、資料保留天數、備份 |
| `config/auth.yaml` | `auth`:token issuer(MCP Gate 或 OIDC)與 audience、演算法、scope、主控台登入與管理員角色、revocation feed、工具核准 |
| `config/models.yaml` | `rag.profile`,以及各模型跑在哪:`rag.embedding`、`rag.llm`、`rag.contextual_llm`、`rag.rerank`、`rag.asr`、`rag.parsing` |
| `config/mcp.yaml` | `app.tool_prefix`、`auth.dynamic_tools`(每個資料夾一個工具)、`modules.enabled` |
| `config/retrieval.yaml` | `rag.indexing`、`rag.chunking`、`rag.contextual_retrieval`、`rag.vector_store`、`rag.retrieval`(含 `segmenter`) |
| `config/system.yaml` | `server`、`logging`、`app.name` / `title` / `description`、`metrics`([`/metrics`](metrics.zh-TW.md)) |

每個檔案都照合併後設定的結構寫:`models.yaml` 以 `rag:` 開頭,`mcp.yaml` 裡是 `app: {tool_prefix: …}`。
`rag:` 這類區段可以出現在好幾個檔案,但**同一個設定只能寫在一個檔案**:同一個設定出現在兩個檔案,啟動會失敗,錯誤訊息會指出
是哪兩個檔案。六個檔案都必須存在。`--config-dir` 可以讓伺服器改讀別的目錄(預設 `config`)。

模組的接線(每個模組載入哪個 router 或 MCP 工具註冊函式)寫在程式裡,在 `src/config/modules.py`;`mcp.yaml` 只列出啟用的模組
(`folder`、`file`、`rag_indexing`、`rag_query`、`rag`、`media`、`admin`)。

**環境變數。** `main.py` 會在讀設定檔之前,先載入專案根目錄的 `.env`,而且 `.env` 優先於 shell 裡已經 export 的同名變數。
[`.env.example`](../.env.example) 列出所有變數。值為空代表「未設定」。

| 變數 | 設定 | 檔案中的預設值 |
|---|---|---|
| `DATABASE_URL` | `database.url` | `postgresql://postgres:CHANGE_ME@localhost:5432/folio` |
| `DATABASE_PORT` | `database.port`(只在 URL 沒寫 port 時使用) | 空 |
| `MCP_GATE_URL` | `auth.issuer`:token 的 issuer,MCP Gate 或 OIDC 供應商;空值 = 只用 API key | `http://localhost:4568` |
| `FOLIO_API_KEYS` | 具名的管理員 API key,`<名稱>:<key>,...`(只從環境變數讀，見 [API key](auth.zh-TW.md#api-key)) | 空 |
| `FOLIO_AUDIENCE` | `auth.audience` | `http://127.0.0.1:5039/mcp` |
| `MCP_GATE_INTERNAL_URL` | `auth.internal_url`：issuer 位址在這裡連不到時，Folio 改從這個位址抓 MCP Gate 的金鑰與撤銷清單（Docker Compose：`http://mcp-gate:4568`）；權杖仍拿 `auth.issuer` 比對 | 空(= issuer) |
| `FOLIO_REVOCATION_ENABLED`、`FOLIO_REVOCATION_CLIENT_ID`、`FOLIO_REVOCATION_CLIENT_SECRET` | `auth.revocation.*` | `false`、空、空 |
| `FOLIO_TOOL_POLICY_ENABLED` | `auth.tool_policy.enabled` | `false` |
| `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY` | `rag.embedding.*` | `http://localhost:7075/v1`、`not-needed` |
| `LLM_BASE_URL`、`LLM_API_KEY` | `rag.llm.*` | `http://localhost:5052/v1`、`not-needed` |
| `CONTEXTUAL_LLM_BASE_URL`、`CONTEXTUAL_LLM_API_KEY` | `rag.contextual_llm.*`(在 `models.yaml` 中預設註解掉) | 空(沿用 `rag.llm`) |
| `RERANK_BASE_URL`、`RERANK_API_KEY` | `rag.rerank.*` | `http://localhost:8787`、`not-needed` |
| `ASR_BASE_URL`、`ASR_API_KEY`、`ASR_MODEL` | `rag.asr.*`:OpenAI 相容的轉錄端點([升級到 1.5](migrate-1.5.zh-TW.md#語音轉文字)) | 空(上傳音訊會被拒絕) |
| `ASR_CA_FILE` | `rag.asr.ca_file`:為該端點額外信任的 PEM CA 憑證(Forgeyard 自己的 CA) | 空 |
| `VISION_BASE_URL`、`VISION_API_KEY`、`VISION_MODEL` | `rag.parsing.vision.*`:讀取 PDF 與圖片的 OpenAI 相容視覺模型([升級到 1.5](migrate-1.5.zh-TW.md#pdf-與圖片)) | 空(PDF 從文字層讀取,拒絕上傳圖片) |
| `VISION_CA_FILE` | `rag.parsing.vision.ca_file`:該端點的私有 CA(PEM),例如 Forgeyard 的 | 空 |
| `CKIP_DEVICE` | `rag.retrieval.ckip_device` | `cpu` |
| `FOLIO_SEGMENTER` | `rag.retrieval.segmenter` | 空(= profile 的預設；Docker 映像檔設為 `jieba`) |
| `METRICS_TOKEN` | `metrics.token`:`GET /metrics` 需要的 bearer token([監控指標](metrics.zh-TW.md)) | 空白(只限本機) |

`main.py` 自己讀的變數：`FOLIO_CONFIG_DIR`（`--config-dir` 的預設值，`config`）、`FOLIO_LOG_DIR`（日誌檔
目錄，`logs`；設了但為空 = 只輸出到主控台，Docker 映像檔就是這樣）與 `NO_COLOR`（主控台輸出不帶顏色碼）。
Docker 映像檔自己的 `models.yaml` 還會讀幾個變數（模型名稱、重排序 API），見[部署 Folio](deploy.zh-TW.md)。

你最可能會動到的設定:

| 變數 / 設定 | 預設 | 用途 |
|------------|------|------|
| `DATABASE_URL` | `postgresql://…/folio` | PostgreSQL DSN。需 **pgvector** 擴充。用**同步** `postgresql://`（psycopg2),不要 `+asyncpg`。 |
| `server.port` | `5039` | HTTP + MCP 綁定 port。MCP 端點是 `/mcp`。 |
| `FOLIO_STORAGE_ROOT` | 專案根目錄 | 放 `storage/`（上傳檔案與主控台 session 金鑰）的目錄。 |
| `database.backup.{dir,enabled,interval_hours,keep,pg_bin_dir}` | `backups`、`false`、`24`、`7`、PATH | `main.py backup` 寫出封存檔的位置,以及伺服器自己的備份排程(預設關閉)與保留份數,見[備份與還原](backup.zh-TW.md)。 |
| `database.backup.folder_import_max_mb` | `2048` | console **Import** 接受的資料夾封存檔上限(MB);上傳以串流寫入,一超過就回 413,見[在 console 裡](backup.zh-TW.md#在-console-裡)。 |
| `FOLIO_INDEXING_CONCURRENCY`、`FOLIO_PER_FILE_TIMEOUT_SECONDS`、`FOLIO_JOB_TIMEOUT_SECONDS` | 取自 `rag.indexing` | 索引上限的執行期覆寫。改名前的 `RAG_*` 舊名仍可用,但會記一筆 deprecation 警告。 |
| `auth.enabled` / `MCP_GATE_URL` / `FOLIO_AUDIENCE` | `true` / MCP Gate 位址 / 本伺服器 `/mcp` URL | 對 issuer 驗證 token(`auth.issuer`、`auth.audience`):MCP Gate 或任何 OIDC 供應商，見[登入方式](auth.zh-TW.md#登入方式)。 |
| `auth.algorithms` | `[RS256, ES256]` | 接受的 token 簽章演算法，只能是非對稱演算法(`none` 與 HS* 會讓啟動失敗)。 |
| `auth.console.session_hours` | `8` | 主控台 session 最長時數(token 到期時也會一併結束)。 |
| `auth.console.session_secret` | *(自動產生)* | 簽 session cookie 的金鑰,可用 `${ENV_VAR}`。未設定時會產生一次並存到 `storage/.console_session_secret`(已 gitignore),重啟後 session 仍有效。 |
| `auth.console.secure_cookie` | `auto` | Cookie 的 `Secure` 旗標:`auto` = 只在 https 時加上;放在 TLS 終結的 proxy 後面時設 `true`。 |
| `auth.console.admin_scope` | `rag:admin` | 解鎖主控台全域設定的 scope。 |
| `auth.console.admin_claim` / `admin_values` | 空 / `[]` | 也用角色或群組 claim 給管理權限，例如 `realm_access.roles` / `[folio-admin]`,見[用角色或群組給管理權限](auth.zh-TW.md#用角色或群組給管理權限)。 |
| `auth.revocation.*` | 停用 | MCP Gate revocation feed,讓被撤銷的 token 在到期前就失效——見 [Token 撤銷](auth.zh-TW.md#token-撤銷)。 |
| `auth.tool_policy.*` | 停用 | 在 `/mcp` 執行 MCP Gate 的工具核准與存取規則(使用撤銷 feed 的 client)——見 [工具核准與存取規則](auth.zh-TW.md#工具核准與存取規則)。 |
| `rag.embedding.{model,dimension}`、`EMBEDDING_BASE_URL` | `intfloat/multilingual-e5-large`、`1024`、`:7075/v1` | embedding 模型;`dimension` **必須**等於模型實際輸出維度。 |
| `rag.llm.model`、`LLM_BASE_URL` | `openai/gpt-oss-120b`、`:5052/v1` | 主要的 LLM:回答(Search Playground)、評估,以及 contextual 前綴(除非 `rag.contextual_llm` 另外指定)。 |
| `rag.contextual_llm` | 未設定(沿用 `rag.llm`) | 只用來寫 contextual 前綴的選用模型。它每個 chunk 只寫一句簡短的上下文,用小而快的模型就夠了;而且每個 chunk 都要跑一次,換成小模型能省下大量索引時間與費用。未設定的欄位沿用 `rag.llm`。 |
| `rag.rerank.{model,base_url}` | `mixedbread-ai/mxbai-rerank-base-v2`、`:8787` | cross-encoder 重排器。 |
| `rag.rerank.score_threshold` / `auto_template` | `0.0` / `true` | 濾掉分數低於門檻的結果（mxbai-rerank-v2 適合 0.5）;自動套用 mxbai-v2 的對話格式 prompt。 |
| `rag.rerank.gap_threshold` | `0.5` | 知識缺口分析:最高 rerank 分數低於此值即視為「沒有好的匹配」。 |
| `rag.retrieval.rerank_pool` | `per_list` | cross-encoder 評分的對象:`per_list` = 向量檢索前 `rerank_dense_candidates` 名 + BM25 前 `rerank_sparse_candidates` 名;`fused` = 融合清單的前 `max(3 × top_k, rerank_candidates)` 名(先前的行為)。即時生效。 |
| `rag.retrieval.rerank_dense_candidates` / `rerank_sparse_candidates` | `30` / `10` | `per_list` 候選池的深度(向量端不低於 3 × `top_k`)。越大召回餘裕越多,每多一對約多 6 ms;可即時調整(0–200)。 |
| `rag.retrieval.max_search_folders` | `20` | 跨資料夾搜尋(`POST /api/search`):每次查詢最多搜尋幾個資料夾,最近更新的優先;其餘列在 `skipped_folders`(`folder_limit`)。可即時調整(1–200)。 |
| `rag.retrieval.rerank_candidates` | `60` | 僅用於 `fused` 候選池:`max(3 × top_k, 此值)` 個融合候選送進 cross-encoder;可即時調整(1–200)。 |
| `rag.retrieval.mcp_response_token_budget` | `6000` | MCP 搜尋回應的估算 token 上限;超過時省略排名最低的結果並在回應中註明。`0` = 不限制。 |
| `rag.retrieval.min_relevance` | 隨附設定檔為 `0.9`(未設定時 `0`) | MCP 搜尋:最高 rerank 分數低於此值 → `low_relevance: true`(只標記、不刪除)。依模型而定;`0` = 關閉。 |
| `rag.retrieval.query_rewrite.enabled` / `technique` / `threshold` / `timeout` | `false` / `translate` / `0.95` / `10` | [查詢改寫](how-it-works.zh-TW.md#query-rewriting):第一次搜尋的最高 rerank 分數低於 `threshold` 時,由 LLM(`rag.llm`)寫出另一個查詢再搜一次。`translate` 用另一種語言(中 ↔ 英)搜尋,兩份結果依分數合併;`rewrite` 改用更清楚的說法搜尋,保留較好的那一份。`timeout`(秒)是 LLM 呼叫的上限;逾時或出錯時回傳第一次的結果。需要 reranker。可即時調整;MCP 呼叫可用 `rewrite` 逐次覆寫。 |
| `rag.asr.*` | `openai-compatible`,沒有端點 | 透過 OpenAI 相容的 `POST {base_url}/audio/transcriptions` 轉錄音訊(Forgeyard、speaches、vLLM、OpenAI)。沒有 `base_url`,或 `rag.asr.enabled: false` 時,上傳音訊會以 422 拒絕並說明原因。`rag.asr.provider` 只接受 `openai-compatible`:在程序內執行的 `fireredasr` 與 `docling-whisper` **已在 1.5 移除**,設定若仍寫它們,啟動會被拒絕並指向[遷移指南](migrate-1.5.zh-TW.md#語音轉文字)。 |
| `rag.sources.directory_roots` | `[]`(關閉) | [資料夾來源](sources.zh-TW.md)可以讀取的伺服器目錄:絕對路徑,只能在設定檔裡指定。只有 `rag:admin` 能加入目錄來源,路徑必須在其中一個根目錄底下。拿掉某個根目錄後,它底下的來源在下次同步時就會停止。 |
| `rag.asr.chinese_conversion` | `s2twp` | 轉錄結果的中文字體:`s2twp` 把 whisper 輸出的簡體中文轉成台灣用語的繁體(OpenCC);`none` 保留端點原本的輸出。沒有中文字的文字一律不變。即時生效。 |
| `rag.retrieval.segmenter` | `ckip`(`profile: cloud` 為 `bigram`) | 關鍵字檢索的中文斷詞器:`ckip` · `jieba` · `bigram`（見[運作原理](how-it-works.zh-TW.md)的「中文斷詞」）。 |
| `rag.parsing.pdf` | `auto` | PDF 的讀法:`auto` = `rag.parsing.vision` 有模型與端點時用視覺模型,否則讀 PDF 的文字層;`vision` = 一律用模型(沒有模型時拒絕);`text` = 一律讀文字層。沒有視覺模型時,沒有文字層的頁面會變成看得見的標記,完全沒有文字的 PDF 會索引失敗,圖片上傳會被拒絕(422)。即時生效。Folio 1.5 不再執行 OCR 或版面模型:`rag.docling`、`rag.parsing.images` 與 `pdf: local`/`cloud` 會讓啟動失敗([升級到 1.5](migrate-1.5.zh-TW.md#pdf-與圖片))。 |
| `rag.parsing.vision.*` | 無 | 視覺模型:`provider`、`model`、`base_url`、`api_key`、`ca_file`(環境變數 `VISION_*`)。每一頁 PDF 與每張圖片都由它轉錄。 |
| `rag.contextual_retrieval.max_doc_chars` | `60000` | 每個 chunk 交給 LLM 的文件文字上限。LLM 讀的是大綱加上 chunk 所在章節,以 chunk 為中心最多 12,000 字元。 |
| `rag.retrieval.*` | — | Top-K、相似度門檻、BM25 候選數、`hybrid_fusion`（`rrf`/`concat`）、auto-merging。可從主控台即時調,或用 **High Precision / Balanced / High Recall** 預設。 |
| `rag.profile` | `local` | `local` · `hybrid` · `cloud` —— 見[雲端 profile](#雲端-profile)。 |
| `rag.<role>.{timeout,max_retries}` | 各角色不同 | 每個模型角色的請求逾時與重試（429 / 5xx / 逾時,含退避）。 |

安裝時不再選 GPU(自 1.5.1 起):`uv sync --extra local` 從 PyTorch 的 CPU index 安裝 CPU 版 torch,行程內模型(CKIP、HuggingFace embedding)都跑在 CPU 上。`rag.retrieval.ckip_device`(`CKIP_DEVICE`)只接受 `cpu`;設成 `cuda`、`cuda:N` 或 `auto` 會讓啟動停止([升級到 1.5.1](migrate-1.5.zh-TW.md#升級到-151))。需要 GPU 的模型請放在 OpenAI 相容端點後面。

## 雲端 profile

所有模型都走 API、本機完全不載入任何模型 —— 不需要 GPU、不 import torch、不下載模型。設定 `rag.profile: cloud`,每個角色各給一個 OpenAI 相容端點:

```bash
uv sync                      # 核心安裝:沒有 torch / transformers（本地模型堆疊在 `--extra local`）
export OPENAI_API_KEY=sk-...  # 金鑰從環境變數(.env)來,絕不寫進設定檔
uv run python main.py
```

下面的範例是合併後的 `rag:` 區段;實際寫在檔案裡時,`profile`、`embedding`、`llm`、`contextual_llm`、`rerank`、
`parsing`、`asr` 放在 `config/models.yaml`,`contextual_retrieval` 與 `retrieval` 放在 `config/retrieval.yaml`。

```yaml
rag:
  profile: cloud            # local (default) | hybrid | cloud

  embedding:                # changing it means re-indexing existing folders
    provider: openai        # openai | openai-compatible | azure | vllm | ollama
    model: text-embedding-3-small
    dimension: 1536
    base_url: https://api.openai.com/v1      # any OpenAI-compatible gateway works
    api_key: "${OPENAI_API_KEY}"
    timeout: 60
    max_retries: 3

  llm:                      # answers, evaluation, and contextual prefixes unless overridden
    provider: openai
    model: gpt-4o-mini
    api_key: "${OPENAI_API_KEY}"
  contextual_llm:           # optional: one short sentence per chunk, so a small, fast model
    model: gpt-4.1-nano     # is enough; unset fields inherit from llm

  contextual_retrieval:
    enabled: true
    max_calls_per_file: 2000     # cost guards (0 = unlimited)
    max_tokens_per_day: 5000000

  rerank:
    enabled: true
    api: cohere             # score (vLLM /v1/score) | cohere | jina | generic (OpenAI-compatible /rerank)
    model: rerank-v3.5
    base_url: https://api.cohere.com
    endpoint_path: /v2/rerank
    api_key: "${COHERE_API_KEY}"

  parsing:                  # pdf: auto (default) = this model reads PDFs and images
    vision:
      provider: openai
      model: gpt-4o-mini
      api_key: "${OPENAI_API_KEY}"
    max_concurrency: 4      # page requests in flight, process-wide
    max_pages_per_file: 500
    max_pages_per_day: 5000
    max_figures_per_file: 50  # embedded images described per file; each also counts as a page
    on_page_failure: mark   # mark = keep the file, mark the page | fail

  asr:
    provider: openai-compatible
    base_url: https://api.openai.com/v1
    model: whisper-1
    api_key: "${OPENAI_API_KEY}"
    chinese_conversion: s2twp   # Simplified -> Traditional (Taiwan); none = keep
    segment_seconds: 600    # long audio is uploaded in silence-aligned pieces

  retrieval:
    hybrid_search: true
    # segmenter: bigram     # the cloud default (no model); jieba also works, ckip is rejected
```

profile 做了什麼:

- **驗證。** `cloud` 會拒絕在本機程序內載入的 provider（`huggingface` embedding）,而且**拒絕不是 `${ENV}` 參照的 API 金鑰** —— 雲端金鑰會計費,
  而設定檔是最常被複製流傳的檔案。明確設定 `rag.retrieval.segmenter: ckip` 也會被拒絕。啟動會失敗並列出有問題的設定路徑。`hybrid` 對寫死的金鑰只發警告;
  `local`（預設 —— 既有設定不受影響）不做任何新檢查。
- **不 import 任何本地模型。** HuggingFace embedding 與 CKIP 只在被選用時才 import(視覺模型與語音轉文字在每個
  profile 都一律走端點);啟動時在 log 中列出每個角色跑在哪裡。
  `tests/test_cloud_profile_no_local_models.py` 在沒有本地堆疊的安裝上跑完整流程來證明這點。
- **以視覺模型解析 PDF 與圖片**(所有 profile,設定 `rag.parsing.vision` 之後;沒有設定時 PDF 從文字層讀取)。每一頁由視覺模型轉成 Markdown,所有頁面先接回**同一份**文件再切 chunk,
  標題、麵包屑與表格都能跨頁延續。每頁都會附上前一頁的結尾與目前的標題路徑;頁面以有序區塊並行
  （並行數有上限）;失敗的頁面會退避重試,仍失敗就在文字中標記,而不是讓整個檔案失敗。chunk 保留起始頁碼
  供引用。單檔與每日頁數上限控制成本。金鑰錯誤、憑證不被信任(`rag.parsing.vision.ca_file`)或端點連不上時,檔案會失敗並說明要修什麼,絕不會留下空白索引。
- **語音轉文字**(所有 profile)。音訊重新取樣後,在靜音處切段上傳（每個請求都不會超過上傳上限）,有重試;
  轉錄結果在有語音卻為空、或疑似生成迴圈時會重新請求。
- **每個角色各自的重試與逾時**（`timeout`、`max_retries`）:429 / 5xx / 逾時以指數退避加抖動重試,並遵守 `Retry-After`。
- **中文 BM25。** CKIP 是本地 torch 模型,cloud profile 不載入它,預設改用不需模型的 `bigram` 斷詞;
  也可選 `jieba`(`uv sync --extra jieba`)。明確設定 `rag.retrieval.segmenter: ckip` 會被拒絕 ——
  要用 CKIP 請改用 `profile: hybrid` 並 `uv sync --extra local`。

**主控台。** *Settings* 最上方是 **Model Roles** 面板:每個角色跑在哪、provider、模型與端點、
是否已設定金鑰以及來自哪個環境變數（金鑰值永不回傳）,還有 **Test** 按鈕,用已儲存的設定送出一次最小的真實請求
（一次 embedding —— 會檢查維度 ——、16 token 的對話、給視覺模型的 8×8 圖片、一組 rerank、給語音轉文字的半秒靜音）。
修改需要 `rag:admin` scope。

**執行期設定的金鑰。** 金鑰欄位可以填金鑰本身,或 `${VAR}` 參照;伺服器存的是參照,不是金鑰。只有 `config/models.yaml`
本來就拿來當模型 `api_key` 的變數才能這樣參照,而且該角色指向的伺服器(`base_url` 的 scheme、主機與連接埠)必須是
啟動時的設定讓這個變數使用的伺服器。其他參照一律得到同一個「不允許」錯誤,不論變數存不存在。角色的 `base_url`
改到另一台伺服器時,除非同一次修改給了新金鑰,否則它的金鑰會被清除(回應會說明);繼承 `rag.llm` 金鑰的 LLM 角色,
必須在同一次修改給自己的金鑰。重設一項設定會恢復設定檔(以磁碟上目前的內容為準)裡的值;金鑰則恢復檔案裡的參照。啟動時,違反這些規則的已存金鑰設定會被略過;
會送到未配對伺服器的金鑰參照會被清除,並在日誌中警告。

每日上限存在記憶體中,於 UTC 午夜或重啟時歸零 —— 它是防失控的保護,不是計費。

**計算 chunk token 數**從不下載任何東西:有 `assets/hf_tokenizers/<org>--<model>` 就用它,否則用 `resources/tokenizers/` 內附的 XLM-RoBERTa tokenizer（multilingual-e5 與 bge-m3 用的就是它）,所以全新 clone 搭配 OpenAI 或 Azure embedding 也能直接用。

**解析失敗看得到。** docling 轉換只得到部分結果時會重試一次;仍缺的頁碼會記在檔案上(主控台顯示 *Partial*,REST 狀態回 `warning`)。視覺模型轉錄失敗的 PDF 頁面、以及只以「沒有文字層」標記索引的頁面,也列在同一個警告裡。

## 升級到 1.5.1

1.5.1 用 `uv sync --extra local` 安裝行程內模型,裝的是 CPU 版 torch;`--group cuda | rocm-r714 | cpu`
已移除,帶上它會失敗。`CKIP_DEVICE` 只接受 `cpu`。設定檔不需要改。詳見[升級到 1.5.1](migrate-1.5.zh-TW.md#升級到-151)。

## 從 1.4 升級

**1.5 的不相容變更:** 不再讀取單一的 `config/config.yaml`,也不會自動沿用裡面的值。如果這個檔案還在,啟動時會記一筆錯誤說它被忽略,
然後用六個檔案啟動。

1. pull 之前,先把你的 `config/config.yaml` 移開(上游已刪除這個檔案,`git pull` 不會覆蓋你改過的版本):
   `mv config/config.yaml ~/folio-config-1.4.yaml`。
2. pull 1.5。`config/` 現在是六個附註解的範本。
3. 轉換舊檔:
   ```bash
   uv run python scripts/split_config.py --old ~/folio-config-1.4.yaml --force
   ```
   它會把六個檔案寫進 `config/`(`--force` 會取代範本;`git checkout -- config/` 可以還原),並把機密與每台機器的值寫到
   `.env.split`(權限 600)。它會讀你的 `.env`(`--env-file`),用和伺服器相同的方式展開 `${VAR}` 參照,然後載入新舊兩份設定、
   逐欄比對。輸出只有檔名、變數名稱與提示,絕不印出值;有任何不同就以 1 結束。
4. 把 `.env.split` 合併進 `.env`(同名的行直接取代),然後刪掉它。
5. 啟動伺服器。日誌會顯示 `Config: config/ (+ .env)`。

其他變更:

- **LLM 角色從 4 個變 2 個。** 移除 `rag.answer_llm` 與 `rag.eval_llm`:回答與評估都用 `rag.llm`。`rag.contextual_llm`
  保留,作為 contextual 前綴的選用覆寫。轉換工具會略過這兩段(並提示);`models.yaml` 裡殘留的會被忽略並警告;主控台設定頁
  為它們存下的設定,會在啟動時刪除並警告。
- **語音轉文字只走端點。** `rag.asr.provider: fireredasr` 或 `docling-whisper` 會讓啟動失敗。轉換工具會把它改成
  `openai-compatible` 並註明;請依[遷移指南](migrate-1.5.zh-TW.md#語音轉文字)在 `.env` 設定 `ASR_BASE_URL`、`ASR_API_KEY` 與
  `ASR_MODEL`。在那之前服務照常啟動,但會拒絕上傳音訊。主控台設定頁存過的 provider 會在啟動時刪除並發出警告。
- **不再有程序內的 PDF 或圖片模型。** `rag.docling` 區段、`rag.parsing.images` 或 `rag.parsing.pdf: local`/`cloud`
  會讓啟動失敗。轉換工具會拿掉它們並註明。沒有 `VISION_BASE_URL` / `VISION_MODEL` 時,PDF 從文字層讀取,圖片上傳會被拒絕;
  請依[遷移指南](migrate-1.5.zh-TW.md#pdf-與圖片)設定。從 `.env` 刪除 `DOCLING_DEVICE`;原本的 `hf_offline: true` 改設
  `HF_HUB_OFFLINE=1`。主控台設定頁存過的這些值會在啟動時刪除並發出警告。
- **模組接線**(`modules.<name>.api_router` / `mcp_tools`)不再能設定,只剩 `modules.enabled`。`mcp.yaml` 裡如果有接線區塊,
  或是不認得的模組名稱,啟動都會拒絕。
- **端點、金鑰與裝置**改成 `${VAR:-預設值}` 參照(見上表)。你在 1.4 直接寫死的值,會以該變數名稱移到 `.env`;
  原本就用參照的(例如 `${MY_KEY}`),保留原本的變數名稱。
- `main.py --config <檔案>` 改成 `--config-dir <目錄>`;評估腳本也改用 `--config-dir`。
