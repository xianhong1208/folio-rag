# 資料夾來源

[English](sources.md)

資料夾的檔案除了上傳，也可以從**來源**同步。同步會加入來源的新檔案、取代內容有變的檔案、移除來源已經沒有的檔案，然後為新增或變更的檔案建立索引。同一個資料夾可以同時有上傳的檔案和來源。

Folio 1.9 先提供第一種來源：**伺服器上的目錄**。網址與 sitemap、Git、S3、WebDAV 來源和排程會在同一版的後續 PR 加入；目前要按 **Sync now** 或呼叫 REST 端點才會同步。

## 伺服器目錄

來源可以讀哪些目錄，只能在設定檔裡指定，主控台不能改：

```yaml
# config/retrieval.yaml
rag:
  sources:
    directory_roots: ["/srv/handbook", "/mnt/shared/policies"]
```

空清單（預設）代表目錄來源關閉。只有具管理員權限的人（`rag:admin` scope，或管理員角色、API key，見[驗證](auth.zh-TW.md)）可以在自己的資料夾加入目錄來源，路徑必須在某個根目錄底下（或就是根目錄）。之後由資料夾的擁有者同步或移除。

目錄來源讀取的規則：

- 路徑必須是絕對路徑、不含 `..`，解析符號連結後必須是某個根目錄底下的目錄。加入時檢查一次，每次同步再檢查一次，所以把根目錄從設定拿掉，它底下的來源就會停止；
- 走訪目錄時，只有目標仍在該根目錄內的符號連結才會跟隨，每個目錄只走一次；
- 只讀一般檔案：FIFO、socket、裝置檔都會跳過；開檔時不跟隨符號連結，讀取前再檢查一次；
- 名稱以 `.` 開頭的（隱藏檔、`.git`）會跳過，上傳不接受的檔案類型也會跳過；超過上傳大小上限（100 MB）的檔案會列出並標示錯誤，但不會讀取；
- 可選的 **include** 與 **exclude** glob：不含 `/` 的樣式（`*.md`）比對任何深度的檔名，含 `/` 的（`drafts/*`）比對從來源目錄起算的路徑。

檔案在資料夾裡的名稱是它相對於來源目錄的路徑，例如 `policies/leave.md`。

## 一次同步做什麼

1. **列出**目錄內容。如果有一部分讀不到（權限不足），這次列表就是*不完整*的，這次同步不會移除任何檔案。
2. **比對**每個檔案的變更標記（修改時間與大小）和上次同步的紀錄。標記相同的檔案不會再讀一次。
3. **加入**新檔案。標記有變的檔案會重新讀取並比對 SHA-256：雜湊不同時，取代 Folio 裡同一個檔案的內容，檔案 id、標籤、metadata 和說明都保留。只被 touch 過（內容相同）的檔案算未變更。
4. **移除**來源已經沒有的檔案，但只在列表完整時才做（目錄來源：第一次沒列到就移除）。檔案的 chunk 一併刪除。
5. 在同一個工作裡為新增與變更的檔案**建立索引**。變更檔案中沒變的 chunk 會沿用原本的脈絡句與向量（見[增量重新索引](how-it-works.zh-TW.md#功能細節)）。變更檔案裡手動編輯過的 chunk 會被來源的內容取代，檔案會顯示原本就有的「編輯過的 chunk 已被取代」提示。

同步是 **Jobs** 頁上類型為 `sync` 的背景工作。它和索引工作一樣會佔用資料夾：資料夾有其他工作在跑時，**Sync now** 會回 409。

### 安全規則

- **同步絕不刪除或改寫不是它建立的檔案。**來源加入的每個檔案都記著來源 id（`Files.source_id`），每次取代或移除都會檢查。來源裡的檔案如果和資料夾既有檔案（上傳的，或其他來源的）同名，就不加入：同步回報*衝突*，既有檔案不動。
- **一次移除超過一半就停下來。**如果一次同步會移除來源超過一半的檔案，它什麼都不改，等待確認：來源顯示 *needs confirmation* 和將被移除的檔案。按 **Review and remove**（或送 `confirm_removal: true`）會再同步一次並允許這麼多個移除；如果之後又少了更多檔案，會再停下來。這是為了避免磁碟沒掛上或路徑設錯時把資料夾清空。只有一個檔案的來源也一樣：移除 1 個中的 1 個也會詢問。
- 在 Folio 刪除同步來的檔案，不會刪除來源裡的檔案：下次同步會再加回來。請用 exclude 樣式排除，或在來源端刪除。
- **移除來源時，它的檔案會留在資料夾**，變成一般檔案。不需要的話請在檔案列表刪除。

## 主控台

資料夾頁面有 **Sources** 面板，列出每個來源的路徑與樣式、資料夾裡有幾個檔案來自它、上次同步時間和結果（新增、更新、未變更、移除、衝突、失敗），以及前幾筆衝突與錯誤。**Sync now** 開始同步並追蹤進度；**Remove** 移除來源。管理員會看到 **+ Add directory** 和允許的根目錄；沒有設定根目錄時按鈕停用。資料夾沒有來源時，一般擁有者看不到這個面板。

## REST

這些路由接受主控台 session 或 `Authorization: Bearer <token>`（個人存取權杖或 API key），和 `/api/admin/manage` 其他路由一樣。不是自己的資料夾回 404。

| 方法與路徑 | 用途 |
|---|---|
| `GET /api/admin/manage/source-roots` | 設定的根目錄（限管理員） |
| `GET /api/admin/manage/folders/{id}/sources` | 資料夾的來源，含 `last_status`、`last_run_at`、`last_result`、`file_count` |
| `POST /api/admin/manage/folders/{id}/sources` | 加入來源（限管理員）：`{"kind": "directory", "path": "/srv/handbook/hr", "include": ["*.md"], "exclude": ["drafts/*"]}`；路徑不在根目錄下回 422，資料夾已經同步同一個目錄回 409 |
| `POST /api/admin/manage/folders/{id}/sources/{sid}/sync` | Sync now（202，回傳工作）；同步停下來之後送 `{"confirm_removal": true}`；資料夾忙碌或來源無法執行（根目錄被拿掉）回 409 |
| `DELETE /api/admin/manage/folders/{id}/sources/{sid}` | 移除來源，檔案保留 |

`last_status` 是 `succeeded`、`partial`（有衝突、失敗的項目、列表不完整或索引失敗的檔案）、`failed` 或 `needs_confirmation`。工作的 `result_summary.sync` 有同樣的計數、`conflicts` 與 `errors`（各最多 20 筆）和 `indexed_file_ids`。

```bash
curl -X POST -H "Authorization: Bearer $TOKEN" \
  https://folio.example.com/api/admin/manage/folders/3/sources/1/sync
```

## 儲存

兩張表和一個欄位（migration `20261224a0f001`）：`FolderSources`（類型、設定、誰加入的、上次同步結果）、`SourceItems`（每個列出的檔案：路徑、對應的 Folio 檔案、變更標記、連續漏列次數、最後一次錯誤）和 `Files.source_id`。刪除資料夾會一併刪除它的來源。備份包含這兩張表；匯出單一資料夾不會帶上來源，匯入後的檔案是一般檔案。
