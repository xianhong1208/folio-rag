# 主控台

[English](console.md)

**Retrieval Terminal** 主控台是 `/admin` 的 React SPA。

## 主控台登入

登入方式是貼上一把**發給本服務的 access token**,通常是 MCP Gate 的 personal access token(PAT),或你的 OIDC 供應商發的 access token;也可以貼 [API key](auth.zh-TW.md#api-key)。伺服器會用跟 REST / MCP 呼叫完全相同的方式離線驗證一次(簽章、issuer、audience、到期時間;token 必須帶 `sub` 與 `jti`),通過後設定一個 HttpOnly 的 session cookie。Token 本身不會被儲存,也不會回傳。

- **Session 就是你本人。** 你看到、能管理的,正好是這把 token 所屬使用者擁有的資料夾(資料夾以它的 `sub` 綁定)—— 也就是該使用者每一把 token 透過 REST 與 MCP 能存取的那些。在主控台建立的資料夾同樣歸你所有。其他使用者的資料夾完全看不到。
- **兩個層級。** 任何有效的 token 都能登入並管理自己的資料夾。修改執行期 **Settings**、測試任意端點、讀取設定 **Audit Log** 與全伺服器的儲存用量,需要 **`rag:admin`** scope(設了 `auth.console.admin_claim` 時，有管理員角色也可以;API key 一律是管理員，見[用角色或群組給管理權限](auth.zh-TW.md#用角色或群組給管理權限))。沒有它時,Settings 與 System Health 為唯讀(secret 一律遮蔽),Overview / Index Jobs / Query Analytics 一律只涵蓋自己的資料夾——`rag:admin` 只開放全域設定,永遠看不到其他使用者的資料夾、工作或查詢。管理者另外會在 Overview 看到還有多少資料夾仍屬於 1.4.1 之前的「單一 token」key(見[資料夾歸屬](auth.zh-TW.md#資料夾歸屬))。
- **Session** 持續 `auth.console.session_hours`(8 小時)或到 token 到期為止,取較早者。啟用 [revocation feed](auth.zh-TW.md#token-撤銷) 後,在 MCP Gate 撤銷 token 也會在一個輪詢間隔內結束它的 session;未啟用時,進行中的 session 會持續到到期或按 *Sign out*(驗證是離線的)。

**在 MCP Gate 發 token。** MCP Gate 不需要任何程式修改:

1. *Services* → 打開 Folio 服務 → *Scopes declared by this server* → 新增 **`rag:admin`**。**不要**把它設成 default scope(default 會在每把新 token 上預先勾選)。如果該服務有限制 *Allowed scopes*,也要允許 `rag:admin`。
2. *Issue Token* → *Target service* 選 Folio(audience = `auth.audience`)。給可以改設定的維運者勾選 `rag:admin`;只管理自己資料夾的人不要勾。填上 label 後複製 token —— 它只會顯示一次。

把 token 貼到登入畫面即可。1.4.1 之前建立的資料夾,在建立它的那把 token 再次被使用之前,仍屬於那把 token;一旦使用,就會移到你名下(見[資料夾歸屬](auth.zh-TW.md#資料夾歸屬))。腳本可以不走 cookie,直接帶 `Authorization: Bearer <token>` 呼叫 `/api/admin/*` —— 規則相同,而且不需要 CSRF header。

**開發模式。** `auth.enabled: false` 時沒有登入:任何連得到這個 port 的人都能以完整管理權限使用主控台、看到所有資料夾(在這裡建立的資料夾擁有者為 `console`)。伺服器啟動時會記錄警告。只在可信任的機器上使用。

**網路暴露。** 即使已啟用登入,主控台(`/admin`、`/api/admin/*`)仍應只開放給可信任的網路 —— VPN、內部網路,或做存取限制的反向代理 —— 並以 HTTPS 提供。登入能擋下沒有有效 token 的人,但主控台可以上傳與刪除文件、對你的模型端點發出查詢,且(具 `rag:admin` 時)可修改設定,因此不應直接面對公開網際網路。`/mcp` 與 `/api/rag/*` 本來就設計給 MCP 用戶端連線,只需要有效 token。

| 頁面 | 功能 |
|------|------|
| **Overview** | 活的檢索管線、語料讀數、索引健康、模型服務狀態。 |
| **Library** | 把你所有資料夾的每一份文件放在同一張表,在伺服器端分頁(可依名稱、上傳日期或大小排序)。**篩選欄**可以縮小範圍:標籤與各自的文件數(點一下切換;*any* 或 *all*)、資料夾、檔案類型、上傳日期區間、檔名包含的文字,以及 metadata 條件(key、運算子 —— `=`、*one of*、`≥`、`≤`、*is set*、*is not set* —— 與值)。生效中的篩選會以 chip 顯示在表格上方(點一下即移除),整個檢視都存在網址裡,可以加書籤或分享。在 **search inside documents** 輸入文字,就改成依內容為同一批篩選後的文件排名(最相關段落、命中數與分數,前 50 份);清除後回到列表。**勾選**多列(可跨頁)即可一次加上或移除標籤、設定或清除某個 metadata key,有進度與逐份文件的錯誤清單。**點一列**打開文件面板:資料夾(可連過去)、類型、大小、索引狀態、日期、可編輯的標籤、metadata 與說明、下載,只在這份文件裡搜尋,以及 **Chunks**([chunk 檢視](#chunk-檢視))。手機上篩選欄從 *Filters* 按鈕打開。見[下方](#library)。 |
| **Folders** | 建立資料夾(歸你所有);點進去可上傳檔案(可加標籤)、為檔案設定標籤與 metadata(列上的標籤按鈕)、看逐檔索引狀態、把 chunk 和原文件並排檢視([chunk 檢視](#chunk-檢視);AI 脈絡說明與文件原文分開顯示)、重新索引、刪除。**Export** 把資料夾下載成一個封存檔,**Import** 把封存檔匯入成你的新資料夾([說明](backup.zh-TW.md#在-console-裡))。以舊版切塊流程、或以不同於目前設定的 embedding 模型索引的檔案,會標示 **Re-index recommended**;資料夾列表會逐一統計(**N stale**),並可一鍵重建。 |
| **Search Playground** | 對資料夾即時查詢,顯示**逐訊號檢索軌跡** —— Vector · BM25 · Hybrid · Rerank 各自名次並列 —— 並可加 RAG 答案,答案可以按讚或倒讚([答案評分](#答案評分))。點 PDF 來源的引用會在 PDF 裡打開那段文字([PDF 引用](#pdf-引用))。**Filters** 打開與 Library 相同的標籤、metadata 與(選 All folders 時)資料夾篩選,套用在這頁的每一次搜尋。選 **All folders** 可一次搜尋所有資料夾(每筆結果標示所屬資料夾;沒被搜尋的資料夾會列出原因);切換 **Passages / Documents** 可改看依排名的文件與各自最相關的段落。RAG 答案與檢索軌跡只適用於單一資料夾的段落模式。 |
| **Index Jobs** | 索引任務即時串流與進度;可取消執行中的任務。 |
| **Query Analytics** | 查詢量、延遲、零結果率、熱門查詢與知識缺口,以及在 Search 頁給的[答案評分](#答案評分)。 |
| **Evaluation** | 自動生成題組,對 `production`(與 `/api/rag/query` 同一路徑)、純 `vector`、純 `bm25` 評 Recall@k · MRR · nDCG@k;基準差異只與同一題組的歷次結果比較。 |
| **Settings** | 即時、持久化的設定,分四個分頁:**Models**(所有模型連線,各自有 Test 按鈕)、**Indexing**、**Retrieval** 與 **Speech**(功能開關與調校),含檢索預設。修改需要 `rag:admin`。見[下方](#settings)。 |
| **System Health** | 每個外部相依的即時連線狀態。 |
| **Audit Log** | 每次執行期設定變更與變更者的時間軸(`rag:admin`)。 |

## PDF 引用

Search 頁答案裡的引用 `[n]`,如果第 n 張結果卡片的來源是 PDF,點下去會打開那份 PDF;其他檔案類型則和以前一樣捲到那張卡片。每筆 PDF 結果的頁碼也是一個按鈕(`p.3`),點了就在那一頁打開 PDF:Passages 結果、檢索軌跡、Documents 檢視的段落,以及 Library 文件面板的 *Search inside this document* 都有。

檢視器開在引用的那一頁,並在該頁的文字層標出那段文字。比對時只看文字與數字,所以換行、行尾連字號、合字、全形字、中文字之間的空白,以及 chunk 文字裡的 Markdown 符號都不影響。搜尋範圍是引用頁的前一頁、引用頁與後兩頁,跨頁的段落兩頁都會標出,並開在第一個有標記的頁面。標題下方的提示列說明結果:

- **Passage marked on p.N**:段落裡至少 90% 的文字依序找到了。
- **Part of the passage is marked**:找到 20% 到 90%(例如表格,它的 chunk 文字寫成 `列, 欄 = 值`),找到的部分會標出。
- **This page has no text layer**:掃描頁(索引時由視覺模型讀取)。PDF 開在那一頁,不標記。
- **The passage was not found on the text layer**:PDF 開在引用的那一頁,不標記。

用箭頭(或 ← / →)換頁、− / + 縮放(按百分比可回到符合面板寬度),按 Esc 或關閉鈕關掉。手機上檢視器會佔滿整個畫面。

PDF 從 `GET /api/admin/manage/folders/{id}/files/{file_id}/download` 取得,和下載按鈕是同一個路徑,所以只打得開自己的檔案。檢視器與 pdf.js 在第一次打開時才載入,主控台第一次載入只多幾 KB。

## Settings

每個分頁的修改都會集中在底部的同一條列,按 **Apply** 才生效(**Review** 會列出每一項修改,可以個別復原)。每個設定的名稱下方只有一句說明,細節放在名稱旁的 **(i)**。

- **Models** 只放模型連線,一個模型一張卡:Embedding、LLM、Contextual-prefix LLM、Reranker、Vision model 與 Speech-to-text。卡片顯示狀態(*set*、*not set*、*inherits LLM* 或 *off*;*set* 只表示欄位已填好，不代表端點有回應——按 **Test** 後卡片會顯示 *reachable* 或 *unreachable*，直到下次套用設定)、完整的模型名稱、provider 與端點、金鑰來源,以及 **Test**。按 **Edit** 會在卡片裡展開欄位——provider、model、endpoint、key、逾時、重試與範本;有尚未套用修改的卡片會標示出來並保持展開。重新索引的警告放在 Embedding 卡片裡。
- **Indexing**、**Retrieval** 與 **Speech** 放功能開關與調校:PDF 解析模式與頁數上限、contextual retrieval、各項檢索參數、reranker 的開關與門檻、[查詢改寫](how-it-works.zh-TW.md#query-rewriting)(開關、做法、判定搜尋太弱的門檻;Search Playground 的軌跡會顯示是否觸發與搜了哪些查詢),以及語音轉錄。開關打開了但對應模型沒設定時(開了 reranker 卻沒有 rerank 模型、PDF 解析選 `vision` 卻沒有視覺模型、開了轉錄卻沒有端點),會顯示 **Needs a model →**,連到 Models 分頁的那個模型。
- 這三個分頁最上方是**流程條**:upload → parse → chunk → context → embed → search → rerank → answer。點一個階段就會打開它的設定。關掉的階段(contextual retrieval、reranker)會降下來,資料從上方繞過;沒有視覺模型時 PDF 走文字層;音訊會標示是轉錄還是拒收。流程條跟著尚未套用的修改變化,套用前就看得到效果。
- Top K、similarity cutoff、reranker 門檻、auto-merging、鄰近 chunk 擴展、hybrid fusion、contextual retrieval 與 PDF 解析,各有一張以範例資料呈現效果的小圖與一行說明,跟著表單裡的值變化。
- 作業系統設定了「減少動態效果」時,畫面不會有任何移動:流程條與小圖直接顯示最後的狀態。

舊的 `/settings/<section>` 連結(例如 `/settings/reranker`)仍會打開放著該段開關的分頁。

## 答案評分

Search 頁的答案下方有 **Was this answer helpful?** 與讚、倒讚兩個按鈕。按倒讚會立刻存下,接著問哪裡不對:*Wrong answer*(答案錯)、*Missing information*(缺資訊)、*Wrong citation*(引用錯)或 *Other*,另外可以寫一句話。按 **Skip** 或關閉就只留下倒讚、不填原因。改按另一個按鈕會改掉這個答案的評分,不會多一筆。

每筆評分保存當時看到的問題、答案全文與 `[n]` 引用對應的 chunk,以及誰、什麼時候評的。評分會保留到所屬資料夾刪除為止(不隨查詢紀錄一起清除),完整[備份](backup.zh-TW.md)會包含它們,資料夾匯出則不包含:匯出帶的是資料夾內容,評分屬於這台 Folio 的使用者。

**Query Analytics** 依所選的資料夾與期間顯示:熱門查詢旁的讚與倒讚數、倒讚原因統計、被評分的問題與各自的次數和原因,以及最近的倒讚與留言。

API:答案會附 `answer_id`(`POST …/query` 帶 `answer: true` 時,以及 `…/query/stream` 的 `done` frame);`PUT /api/admin/manage/folders/{id}/answers/{answer_id}/feedback` 送 `{question, answer, citations: [{n, node_id, file_name}], rating: 1 | -1, reason, comment}` 即新增或修改評分(`reason` 與 `comment` 只能搭配 `-1`;別人的資料夾回 404)。`GET /api/admin/analytics` 在 `feedback` 底下回傳評分統計。

## Library

側欄的 **Library**(`/admin/library`)列出文件;**Folders**(`/admin/folders`,含 *Index Jobs* 分頁)
用來建立資料夾與上傳。舊的 `/folders` 與 `/jobs` 連結照常可用,`/folders?folder=<id>` 會直接打開該資料夾。

- **篩選是一個 AND 條件**,與 API 的[文件篩選](api.zh-TW.md#文件篩選)相同:文件必須符合每一個 chip。
  多個標籤預設符合*任一*即可;在 Tags 標題切換成 *all* 則須全部符合。同一個 metadata key 的多列會合併
  (`year ≥ 2020` 與 `year ≤ 2024` 就是區間)。metadata 值的型別與編輯框相同:`2024` 是數字、`"2024"`
  是文字、`true` 是布林、`2024-03-01` 是日期。*to* 日期包含當天。
- **網址**保存所有篩選、內容查詢、排序與頁碼,例如
  `/admin/library?tag=invoice&m=year:gte:2024&sort=name&order=asc`。
- **批次編輯**只對會改變的文件各送一個 `PATCH`(已有該標籤或值的文件不動),一次兩個;失敗的會逐份列出,
  其餘照常寫入。完成後標籤數量與 metadata key 會重新載入。
- **Search inside this document** 會以 `filters.file_ids` 限定這一份文件,執行該資料夾的搜尋。

## Chunk 檢視

在 **Folders** 按檔案的眼睛圖示(或在 Library 文件面板按 **Chunks**),就會把這個檔案的 chunk 和來源文件並排顯示。

- **左邊是 Folio 讀到的文件**:所有 chunk 切出來的原文,含標題、頁碼標記(PDF、xlsx 工作表)與表格。表格依儲存的結構畫出:列、欄、合併儲存格與表頭列。
- **右邊是 chunk**,依順序排列,各自標出頁碼、標題路徑與 AI 脈絡說明。
- **點一個 chunk**,左邊會捲到它對應的段落並標示出來(表格則標示它包含的列)。**在左邊點一下或選取文字**,上方會列出包含這段的 chunk。
- **跨多個 chunk 的表格**:每個 chunk 顯示表頭列和自己那幾列,並標示 *Table · part 2 of 7*。每一列資料只會出現在其中一個部分。
- **很大的文件**每次載入約 20 萬字元;用 *Earlier part* / *Later part* 前後切換,點選 chunk 時會自動載入它所在的那一段。
- **手機上**文件和 chunk 分成兩個分頁;選了 chunk 就會切到它的段落。

索引時會一併存下解析後的文件與每個 chunk 的位置。找不到精確段落的 chunk 會標示 *page only*,不會給一個猜的位置。**Folio 1.7 之前索引的檔案**沒有存下文件:檢視畫面會說明這一點,列出頁面(格式有頁碼時)與每頁的 chunk,並提供 **Re-index this file**,重新索引後就有精確段落。這些檔案的搜尋與 chunk 列表不受影響。

### 編輯 chunk

按 chunk 上的鉛筆圖示就能編輯它的 **context**(搜尋時跟 chunk 一起讀的那句說明;由模型產生的就是 *AI context*)和 **text**。按 **Save** 會把兩者寫回 chunk 自己那一列,並在同一個交易裡更新它的向量與關鍵字索引,所以搜尋立刻找得到新文字,也不會再命中舊文字。資料夾的搜尋快取會一併清掉。

- 向量的算法和索引時一樣:context、檔名與標題路徑,再加上文字,並使用這個檔案索引時的 embedding 模型。如果現在設定的是別的模型,編輯會被拒絕(`embedding_model_changed`),請先重新索引這個檔案。context 加上文字超出模型的輸入長度時,會像索引時一樣把 context 截短,畫面上也會註明。
- 編輯過的 chunk 會標示 **edited**(誰、什麼時候)。左邊仍標出它原本的段落:文件本身沒有改,所以左邊顯示的是這個 chunk 當初的來源。
- auto-merging 可能改回傳的較大區塊,會用它底下的 chunk 重新組成,所以也會是新文字。
- 表格 chunk 也能編輯:改的是它的文字,左邊畫出的表格不會變。
- 文字不能是空的。編輯不保留歷史版本,再存一次就會取代上一次的內容。

**重新索引會蓋掉編輯。** 重新索引會從文件重建檔案的 chunk,編輯過的 chunk 會變回文件原文與模型產生的 context。主控台在每一種重新索引之前(檔案列的重新索引按鈕、*Reindex selected*、*Reindex Folder*、重建過期檔案)都會先算出會被蓋掉的編輯數量,並請你確認;確認過的重新索引不會在檔案上留下紀錄。沒有人確認過的重新索引(上傳了內容不同的檔案、換了切塊流程或模型、沒帶 `edits_confirmed` 的 REST 或 MCP 呼叫)蓋掉了編輯時,檔案的警告會寫明(*Re-indexing replaced N edited chunk(s); their edits are gone*),檔案也會顯示 **Partial**。*Reindex Folder* 會先清掉資料夾的索引,因此蓋掉的編輯不會被計數,也不會留下紀錄。

API:`PATCH /api/admin/manage/folders/{id}/files/{file_id}/chunks/{node_id}`,內容為 `{"text": "…", "context": "…"}`(`node_id` 來自 `/view` 端點);`GET /api/admin/manage/folders/{id}/edited-chunks` 回傳每個檔案編輯過的 chunk 數。要表明這次重新索引可以蓋掉編輯、不留紀錄,在 `POST /api/admin/manage/folders/{id}/files/{file_id}/retry` 與 `POST /api/admin/manage/folders/{id}/retry` 的內容加上 `"edits_confirmed": true`,或在 `POST /api/rag/file/{file_id}/index` 帶 `force=true` 時加上 `edits_confirmed=true`。預設為 `false`。

## 資料夾來源

資料夾頁面有 **Sources** 面板,列出這個資料夾同步的目錄:每個來源的路徑、它建立了幾個檔案、上次同步的時間與結果,
以及 **Sync now** 與 **Remove**。管理員可以在這裡加入目錄(必須在 `rag.sources.directory_roots` 的根目錄底下)。
見[資料夾來源](sources.zh-TW.md#主控台)。

## 升級後重新索引

切塊流程的版本逐檔記錄。以舊版流程索引的檔案照常可用,但資料夾檢視會標示 **Re-index recommended**(`GET /api/rag/file/{id}/index/status` 也會回 `reindex_recommended: true`)。按該列的重新索引按鈕,或用標題列的連結一次選取所有這類檔案,再按 *Reindex selected*。之後逐檔重新索引都是增量的;*Reindex Folder* 則會刪掉資料夾的資料表、全部重建。

不用一個個點開資料夾去找:資料夾列表會在含有這類檔案的資料夾上顯示琥珀色的 **N stale** 標籤(`GET /api/admin/folders` 的 `reindex_recommended_files`),按該列的重新索引按鈕就只會重建那些檔案。

目前的切塊流程是第 3 版(依章節對齊切塊,搭配第 3 版的脈絡說明 prompt),因此在此之前索引的檔案都會被標示。重新索引之前,檔案會保留舊的 chunk,照常可以搜尋。

## 更換 embedding 模型後重新索引

每個檔案也會記錄索引時用的 embedding 模型與維度(`embedding_model`、`embedding_dimension`)。在 `config/models.yaml` 或設定頁改了 `rag.embedding.model` 或 `rag.embedding.dimension` 之後,所有用舊模型索引的檔案會立刻以同樣方式標示 **Re-index recommended**,並計入資料夾的 **N stale** 標籤:它們的向量來自另一個模型,跟新的查詢對不上。標籤的提示文字與 API 的 `reindex_reason` 會說明是哪一種情況(`embedding` 或 `pipeline`)。改回原本的模型,標示就會消失。1.4.2 之前索引的檔案,伺服器啟動時會從資料夾的向量表補上維度;從未記錄模型或維度的檔案,不會因此被標示。
