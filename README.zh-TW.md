# Folio

[![License: MIT](https://img.shields.io/github/license/xianhong1208/folio-rag)](LICENSE)
[![Backend CI](https://github.com/xianhong1208/folio-rag/actions/workflows/backend.yml/badge.svg?branch=dev)](https://github.com/xianhong1208/folio-rag/actions/workflows/backend.yml)
[![Console CI](https://github.com/xianhong1208/folio-rag/actions/workflows/frontend.yml/badge.svg?branch=dev)](https://github.com/xianhong1208/folio-rag/actions/workflows/frontend.yml)
[![Release](https://img.shields.io/github/v/release/xianhong1208/folio-rag)](https://github.com/xianhong1208/folio-rag/releases)

**把一個文件資料夾變成 Claude、Cursor 等任何 MCP 用戶端都能用的搜尋工具:向量 + 中文 BM25 混合檢索、重排,以及自動合併的完整段落,每個資料夾一個 `Folio_<folder>` 工具。**

[文件](docs/how-it-works.zh-TW.md) · [English](README.md) · [路線圖](ROADMAP.zh-TW.md) · [更新紀錄](CHANGELOG.md)

![Search Playground:附引用的答案,以及每筆結果的向量、BM25、融合與重排分數](docs/images/console-search.png)

Folio 是一套開源、給 Model Context Protocol 用的檢索增強生成(RAG)伺服器。每個資料夾會成為一個
`Folio_<folder>` 工具,有 **search**、**list**、**read** 三種模式;另有一個 `folio_find` 工具,依主題、標籤或
metadata 跨你所有資料夾找文件。它是 OAuth 2.1 的
**resource server**:只在本地離線驗證 token,從不簽發。Folio 可以單獨運作;
[MCP Gate](https://github.com/xianhong1208/MCP_Gate) 是和它一起開發、測試的授權伺服器，是登入的其中一種方式;任何 OIDC 供應商(Keycloak、Entra ID、Auth0 等)或 API key 也可以
(見[登入方式](#登入方式))。Folio 在 v1.1.0 以前叫 *Agentic RAG*;資料庫名稱(`agentic_rag`)與儲存目錄結構沿用舊名,
不需要任何遷移。

## 最新消息

**1.4.1:** 資料夾屬於「人」而不是某一把 token,同一位 MCP Gate 使用者的每一把 personal access token
與 OAuth 登入都看到同一組資料夾;登出會在伺服器端結束主控台 session;答案使用提問的語言。詳見
[CHANGELOG](CHANGELOG.md);接下來的規劃見[路線圖](ROADMAP.zh-TW.md)(1.5:Docker 映像檔、備份,以及
透過 OpenAI 相容 API 讀取文件與語音)。

> **1.5 的變更(已在 `dev`,尚未發佈):** `config/config.yaml` 拆成 `config/` 底下的六個檔案,所有機密與每台機器各自的值
> 都放在 `.env`,舊檔不再讀取;移除 `rag.answer_llm` 與 `rag.eval_llm`(回答與評估都用 `rag.llm`)。
> `scripts/split_config.py` 可轉換 1.4 的設定,詳見[從 1.4 升級](docs/configuration.zh-TW.md#從-14-升級)。

> **1.5 已移除(已在 `dev`):** 所有在程序內執行的 OCR、版面與語音模型,以及 `/v1` 媒體端點(現在回 410 Gone)。
> 設定了 OpenAI 相容的**視覺模型**時(`rag.parsing.vision`,例如 [Forgeyard](https://github.com/xianhong1208/forgeyard)
> 上的 Qwen3-VL),PDF 與圖片由它讀取;沒有設定時,PDF 從文字層讀取(掃描頁會變成一個標記),圖片則拒絕上傳。
> 音訊送到 OpenAI 相容的轉錄端點(`rag.asr`,例如 whisper-large-v3-turbo)。設定若仍有 `rag.docling`、
> `rag.parsing.images`、`rag.parsing.pdf: local`/`cloud` 或舊的語音 provider,啟動會被拒絕。詳見
> [升級到 1.5](docs/migrate-1.5.zh-TW.md)。

## 主要功能

- **會合併回來的階層式切塊。** 小的 leaf 用來精準比對,大的 parent 提供完整脈絡,兩者都不跨章節;同一段落
  多處命中時,回傳的是整段。
- **為中文調校的混合搜尋。** 向量(pgvector)與 BM25 以 Reciprocal Rank Fusion 融合;中文先斷詞
  (CKIP、jieba 或 bigram)。
- **Cross-encoder 重排**(`mxbai-rerank-base-v2`、`bge-reranker-v2-m3`),MCP 搜尋也會說明「找不到相關
  內容」。
- **搜尋結果太弱時改寫查詢**(選用)。最佳結果分數偏低時,由 LLM 把問題翻譯或改寫後再搜一次;
  問得清楚的問題不會呼叫 LLM([查詢改寫](docs/how-it-works.zh-TW.md#query-rewriting))。
- **Contextual retrieval。** 索引時由 LLM 為每個 chunk 寫一句脈絡說明;重新索引改過的檔案時,只重做有變動的
  chunk。以舊版切塊流程或其他 embedding 模型索引的檔案,會標示需要重新索引。
- **看得到每個 chunk 從哪裡來。** Console 把檔案的 chunk 和 Folio 讀到的文件並排顯示,標出每個 chunk
  對應的段落,表格也以表格呈現([chunk 檢視](docs/console.zh-TW.md#chunk-檢視))。也能在那裡編輯 chunk 的文字與
  context,搜尋立刻採用([編輯 chunk](docs/console.zh-TW.md#編輯-chunk))。
- **每人各自的資料夾。** 你只看得到自己帳號(MCP Gate 或你的 OIDC 供應商)或自己那把 API key 的資料夾,MCP、REST 與主控台都一樣。
- **MCP Gate 的工具核准與存取規則**(選用,需 MCP Gate 1.6):只列出管理員核准過的工具,依 token 套用規則,
  缺少 scope 時回應 step-up 挑戰;搭配 MCP Gate 1.7 時,每次工具呼叫都會回報給 MCP Gate,並套用它的配額
  ([工具核准](docs/auth.zh-TW.md#工具核准與存取規則))。
- **文件的標籤與 metadata。** 為檔案加上標籤與扁平的 key/value metadata(客戶、年份、到期日…),再用它們
  篩選搜尋,或列出你所有資料夾裡符合條件的文件([文件篩選](docs/api.zh-TW.md#文件篩選))。
- **從來源同步的資料夾。** 資料夾可以跟著伺服器上的一個目錄:同步會加入新檔案、就地取代有變的檔案(標籤與
  metadata 保留)、移除目錄裡已經沒有的檔案,只為有變的部分建立索引。同步絕不動不是它建立的檔案,一次會移除
  超過一半檔案時會先等確認([資料夾來源](docs/sources.zh-TW.md))。網址、Git、S3、WebDAV 來源與排程接著推出。
- **跨資料夾搜尋,以文件為單位。** 一次搜尋你所有(或部分)資料夾,所有資料夾的候選只重排一次;結果可以是段落,
  或依最佳段落排名、附上摘錄的文件([跨資料夾搜尋](docs/api.zh-TW.md#跨資料夾搜尋))。
- **多種格式。** PDF、Office(含舊版與 RTF)、OpenDocument、HTML 與 MHTML、Markdown、EPUB、電子郵件、
  掃描的 PDF 與圖片(由 Qwen3-VL 等視覺模型讀取,表格保持表格,圖表寫成文字說明以便搜尋;沒有視覺模型時 PDF
  從文字層讀取)與音訊
  (由 OpenAI 相容端點轉錄,簡體中文會轉成繁體)。
- **用數字說話。** 公開的 205 題黃金測試集與評測工具;主控台可以用 Recall@k、MRR、nDCG@k 為你自己的
  資料夾評分。
- **主控台**在 `/admin`:Library 列出每一份文件,可依標籤、metadata、資料夾、類型與日期篩選、依內容搜尋、
  批次編輯標籤與 metadata,並有文件面板;資料夾與檔案、顯示逐訊號軌跡的 Search Playground(PDF 引用會開在標出的段落)、索引任務、答案按讚或倒讚、查詢分析與知識缺口、
  評測、即時設定(模型連線集中在一個分頁,其他分頁是功能開關,附流程條與效果小圖)、健康狀態與稽核紀錄。
- **一個指令備份與還原。** `main.py backup` 把資料庫、每個資料夾的向量與儲存的檔案一起封存,附上一份
  `main.py restore` 會檢查的 manifest;伺服器也能依排程自動備份。`main.py export-folder` /
  `import-folder` 可以把單一資料夾連同檔案與索引搬到另一個 Folio,或留一份副本;console 的 Folders 頁面也能做。
- **Prometheus 監控指標**在 [`/metrics`](docs/metrics.zh-TW.md):請求、搜尋各階段延遲、MCP 工具呼叫、
  索引工作與模型端點呼叫,任何標籤都不含資料夾或使用者名稱。
- **自架或雲端模型。** Embedding、LLM、reranker、視覺模型與語音轉文字都走 OpenAI 相容端點,可以是你自己
  GPU 上的服務(例如 Forgeyard)或雲端 API;僅有的行程內模型 —— CKIP 斷詞與選用的 HuggingFace embedding ——
  跑在 CPU 上。

## 安裝

**用 Docker**（輕量的雲端 profile 映像檔 `tonyhuang1101/folio`，加上 PostgreSQL 與 pgvector；所有模型都是
OpenAI 相容端點，例如 Forgeyard 或 vLLM）：

```bash
git clone https://github.com/xianhong1208/folio-rag.git && cd folio-rag
cp .env.example .env      # POSTGRES_PASSWORD、模型端點與名稱、MCP Gate：見「Docker」一節
docker compose up -d      # 在 .env 加上 COMPOSE_PROFILES=mcp-gate，就會在同一個 stack 跑 MCP Gate
```

[部署指南](docs/deploy.zh-TW.md)說明映像檔、模型端點、issuer 與 audience 如何和 MCP Gate 對齊、反向代理與
HTTPS、備份和升級。

**從原始碼安裝**（`local` 與 `hybrid` profile 的程序內模型需要這種方式）。你需要：

- Python 3.12 與 [uv](https://docs.astral.sh/uv/);
- 裝了 **[pgvector](https://github.com/pgvector/pgvector)** 擴充的 **PostgreSQL**;
- **embedding**、**LLM** 與 **reranker** 模型的 OpenAI 相容端點([vLLM](https://github.com/vllm-project/vllm)、
  Ollama、[Forgeyard](https://github.com/xianhong1208/forgeyard) 或雲端服務);
- 處理舊版 Office 檔與 RTF 需要 LibreOffice(`soffice`)。

```bash
git clone https://github.com/xianhong1208/folio-rag.git
cd folio-rag

# 行程內模型(CKIP、HuggingFace embedding)需要 `local` extra,它會帶入 CPU 版的 torch。
# 全雲端:直接 `uv sync`。
uv sync --extra local

cp .env.example .env         # DATABASE_URL(PostgreSQL + pgvector)、模型端點與金鑰、
                             # MCP_GATE_URL / FOLIO_AUDIENCE:所有機密與每台機器各自的值
# 模型、檢索調校、port:config/models.yaml、retrieval.yaml、system.yaml(裡面沒有機密)

uv run python main.py        # 啟動時會建立 schema 並執行 migration
```

Folio 監聽 `http://0.0.0.0:5039`:MCP 端點是 `/mcp`,主控台是 `/admin`。請用擁有 `.venv` 的使用者執行:
NLTK 3.10.4 起會拒絕其他帳號擁有或可寫入的資料檔,較長的純文字段落就會無法切分
(`chown -R <執行服務的使用者> .venv`)。

## 登入方式

MCP Gate 不是必要的，從下面選一種(issuer 與 API key 也可以同時開):

| 方式 | 設定 | 適合誰 | 可以用什麼 | 限制 |
|---|---|---|---|---|
| **不登入** | `auth.enabled: false` | 一個人，在可信任的機器上，或在你能控管的網路後面 | 所有功能，不必另外架伺服器 | 沒有登入：連得到這個 port 的人都是管理員，看得到所有資料夾。啟動時伺服器會記一筆警告。 |
| **MCP Gate**(預設) | `MCP_GATE_URL`、`FOLIO_AUDIENCE` | 多人使用，或用 OAuth 登入的 MCP 用戶端 | 每人各自的資料夾、personal access token;可選擇開啟：約 30 秒內生效的撤銷、工具核准、存取規則與配額 | 要多跑一個服務 |
| **其他 OIDC / OAuth 2.1 供應商**:Keycloak、Entra ID、Auth0、Authentik 等 | `MCP_GATE_URL` 設成它的 issuer、`FOLIO_AUDIENCE`;可另設 `auth.console.admin_claim` | 多人使用，用既有帳號單一登入，或用 OAuth 登入的 MCP 用戶端 | 每人各自的資料夾;透過 OIDC discovery 取得簽章金鑰;RS256 與 ES256;管理權限來自 `rag:admin` scope 或角色、群組 claim(例如 Keycloak 的 `realm_access.roles`) | access token 必須是帶 Folio audience 的 JWT:Keycloak 要加 audience mapper;Google 的 access token 是不透明的，不能用。沒有撤銷清單、工具核准與配額(只有 MCP Gate 有)。詳見[登入方式](docs/auth.zh-TW.md#登入方式)。 |
| **API key** | `FOLIO_API_KEYS=<名稱>:<key>,...`;沒有 issuer 時設 `MCP_GATE_URL=`(空值) | 一個人或幾支程式，不必架其他伺服器 | `/mcp`、REST 與主控台都能用的 Bearer key;每把 key 都是管理員，有自己的資料夾(`key:<名稱>`) | 沒有到期時間，也沒有個人帳號：要停用就從環境變數拿掉並重新啟動。支援 OAuth 的用戶端要手動設定 `Authorization` header。詳見 [API key](docs/auth.zh-TW.md#api-key)。 |

## 快速開始

這一節使用 MCP Gate。只想在本機快速試用、不架 MCP Gate 的話，在 `config/auth.yaml` 設定
`auth.enabled: false`,或在 `.env` 設 `MCP_GATE_URL=` 與 `FOLIO_API_KEYS=me:<至少 32 個字元的 key>`,
跳過第 1、2 步(各自能做什麼、有什麼風險，見[登入方式](#登入方式);用 key 時，下面的 `<TOKEN>` 就填那把 key)。
請先在 MCP Gate 註冊 Folio:MCP Gate 只會為它認得的 audience 簽發 token。

**1. 在 MCP Gate 註冊伺服器。** *Services → Register Service*,填入這台伺服器的 host、port 與路徑
(`/mcp`)。audience 預設就是 MCP 網址,例如 `http://127.0.0.1:5039/mcp`。

**2. 讓 Folio 指向 MCP Gate**,寫在 `.env`(由 `config/auth.yaml` 讀取):

```bash
MCP_GATE_URL=http://localhost:4568          # MCP Gate 網址(token 的 issuer)
FOLIO_AUDIENCE=http://127.0.0.1:5039/mcp    # 必須和在 MCP Gate 註冊的 audience 一字不差
```

**3. 建立資料夾並加入文件**,可以在主控台(*Folders → New Folder → Upload Files*,用 MCP Gate 發的
personal access token 登入),或透過 REST:

```bash
curl -X POST http://127.0.0.1:5039/api/folders/ \
  -H "Authorization: Bearer <TOKEN>" -H "Content-Type: application/json" \
  -d '{"name":"product-docs"}'
```

**4. 連接用戶端。** 支援 OAuth 的用戶端不需要事先準備任何東西:

```bash
claude mcp add --transport http folio http://127.0.0.1:5039/mcp
```

第一次使用時,用戶端會向 MCP Gate 註冊並顯示同意畫面;之後就會出現 `Folio_product-docs` 工具。腳本則把
personal access token 放在 bearer header 傳入。

**5. 提問。**

```
Folio_product-docs  mode="search"  query="how do I rotate the signing key?"
```

你會拿到相符的段落,屬於同一段的會合併在一起,每筆都附相關度分數、來源檔案與標題。

不確定在哪個資料夾?先找文件,再到文件裡搜尋:

```
folio_find  query="signing key rotation"  filters={"tags_any": ["runbook"]}
Folio_product-docs  mode="search"  query="how do I rotate the signing key?"  file_ids=["<file_id>"]
```

`folio_find` 跨所有資料夾為你的文件排名(每份附它所屬的資料夾工具、標籤、metadata 與簡短片段);不給
`query` 時,則依標籤、metadata、類型或上傳日期列出文件。見 [MCP 工具](docs/api.zh-TW.md#mcp-工具)。

## 部署方式

| Profile | 模型 | 安裝 |
|---|---|---|
| `local`(預設) | 什麼都可以。內附的設定呼叫自架的 embedding、LLM 與 reranker 端點,並在行程內執行 CKIP 斷詞;視覺模型與語音轉文字一律走端點 | `uv sync --extra local` |
| `hybrid` | 同上,用於自架與雲端端點混用;直接寫在設定檔裡的 API 金鑰會被警告 | 同 `local` |
| `cloud` | 每個角色都是 HTTP 端點,金鑰必須是 `${ENV}` 參照;不需要 torch,也不下載模型 | `uv sync` |

用 `rag.profile` 設定,詳見[雲端 profile](docs/configuration.zh-TW.md#雲端-profile)。主控台請只開放在可信任的網路,或放在有 HTTPS 的反向代理後面;`/mcp` 與 `/api/rag/*` 需要有效的
token。**Docker 映像檔**就是 `cloud` profile,附 PostgreSQL + pgvector 與選用 MCP Gate 的 compose 檔;
程序內模型則需要從原始碼安裝。[部署指南](docs/deploy.zh-TW.md)有 nginx 與 Caddy 範例、備份和升級。資料庫和 `storage/`(上傳檔)是同一套資料:
少了其中一個,啟動時會[拒絕啟動](docs/deploy.zh-TW.md#少了其中一部分時),不會在沒有資料的情況下跑起來。

## 文件

| | |
|---|---|
| [運作原理](docs/how-it-works.zh-TW.md) | 檢索管線、檢索細節(BM25、斷詞、重排、延遲、相關度門檻)、量測檢索品質、每項功能的細節 |
| [部署 Folio](docs/deploy.zh-TW.md) | Docker 映像檔與 compose 檔、模型端點(Forgeyard、vLLM)、issuer 與 audience 如何和 MCP Gate 對齊、反向代理與 HTTPS、備份、升級 |
| [設定](docs/configuration.zh-TW.md) | 六個設定檔與 `.env`、常用的每個設定、雲端 profile、從 1.4 升級 |
| [升級到 1.5](docs/migrate-1.5.zh-TW.md) | 讀取 PDF 與圖片的視覺模型(Forgeyard 上的 Qwen3-VL)或文字層、透過端點的語音轉文字、私有 CA、舊設定會怎樣 |
| [驗證](docs/auth.zh-TW.md) | 登入方式(MCP Gate、Keycloak 等 OIDC 供應商、API key)、用角色給管理權限、資料夾歸屬、token 撤銷 feed,以及 MCP Gate 的工具核准與存取規則 |
| [主控台](docs/console.zh-TW.md) | 登入、兩種權限層級、每個頁面、升級或更換 embedding 模型後重新索引 |
| [資料夾來源](docs/sources.zh-TW.md) | 從伺服器目錄同步資料夾:允許的根目錄、一次同步做什麼、安全規則、主控台面板與 REST 路由 |
| [API 參考](docs/api.zh-TW.md) | MCP、REST、主控台與健康檢查端點 |
| [備份與還原](docs/backup.zh-TW.md) | `main.py backup` / `restore`、排程備份、搬到另一台機器、匯出與匯入單一資料夾 |
| [PostgreSQL 維運](docs/operations-postgres.md) | 連線數預算與資料庫維護(英文) |
| [監控指標](docs/metrics.zh-TW.md) | Prometheus `/metrics`:量測項目、保護方式、抓取設定與查詢範例 |
| [開發](docs/development.zh-TW.md) | 架構、檢查、CI 與發布 |
| [檢索評測](evals/README.md) | 黃金測試集、評測工具與 baseline(英文) |

## 參與貢獻

歡迎 issue 與 pull request。從 `dev` 開分支,pull request 開回 `dev`。程式碼與註解使用英文;
主控台依決定只有英文。送出前先跑 [docs/development.zh-TW.md](docs/development.zh-TW.md) 裡的檢查:
`uv run pytest`、`uvx ruff check .`,改了主控台的話再到 `frontend/` 跑 `npm test` 與 `npm run build`。

## 授權

[MIT](LICENSE)。PDF 頁面以 PDFium(`pypdfium2`,Apache-2.0 / BSD-3-Clause)轉成圖片,
不使用 AGPL 授權的 PyMuPDF。

### 第三方授權

Folio 本身的程式碼是 MIT。部分選用元件使用其他授權;若要再散布包含它們的安裝或映像,請先確認:

- `--extra local`:`ckip-transformers` 以及它下載的 CKIP 模型是 **GPL-3.0**。改用 `jieba`(MIT)或
  `bigram` 分詞器即可避開;發布的 Docker 映像不包含它。
- Docker 映像另含 PostgreSQL 用戶端工具(PostgreSQL License)與 Debian 套件,各依其授權。
