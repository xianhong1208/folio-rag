# 備份與還原

[English](backup.md)

`main.py backup` 會寫出一個封存檔,裡面有讓一個 Folio 完整回來所需的一切:資料庫(每張表,包括每個
資料夾的 pgvector 表 `data_<id>_<uuid>` 與其中的向量和索引)、`storage/` 底下的檔案,以及一份
manifest。`main.py restore` 則把封存檔還原到空的資料庫與 `storage/`。伺服器也可以依排程自動備份。

## 封存檔裡有什麼

`folio-backup-<UTC 時間>.tar` 是一般的 tar 檔:

| 項目 | 內容 |
|---|---|
| `database.dump` | Folio 資料庫的 `pg_dump --format=custom`(已壓縮) |
| `storage/…` | `storage/` 底下的每個檔案:上傳的檔案、各自的解析後文件(`<file id>.view.json.gz`)與主控台的 session 密鑰(不含 Folio 的工作目錄 `storage/.folio-work/`) |
| `manifest.json` | 封存檔的來源資訊(見下),以及其他每個項目的 SHA-256 |

manifest 記錄了 Folio 版本、資料庫 migration revision、embedding 模型與維度(以及是否被設定頁面
覆寫)、關鍵字搜尋用的斷詞器、已索引檔案實際使用的 embedding 模型、每個資料夾的檔案數與 chunk
數、當時正在跑的索引工作、資料庫有紀錄但檔案已不存在的項目,以及 `pg_dump` 與伺服器的版本。

封存檔含有所有文件與主控台用來簽 session 的密鑰,請把它當成資料庫本身一樣保管。

## 需求

- PostgreSQL 用戶端工具 `pg_dump`、`pg_restore` 與 `psql`,**主版本要和伺服器相同或更新**(例如
  PostgreSQL 15–17 的伺服器用 `apt install postgresql-client-17`)。不在 `PATH` 上的話,設定
  `database.backup.pg_bin_dir`(例如 `/usr/lib/postgresql/17/bin`)。比伺服器舊的 `pg_dump`
  會在執行前就被拒絕。還原時用的 `pg_restore` 不能比做出封存檔的 `pg_dump` 舊(manifest 有寫是哪一版)。
- 不需要 superuser。`DATABASE_URL` 的角色要擁有 Folio 的資料表(由 Folio 自己建立的表就是)。
  要還原到新的資料庫,角色需要 `CREATEDB`,而且新資料庫裡要有 `vector` extension:pgvector 不是
  trusted extension,所以角色不是 superuser 時,要先請管理員在新資料庫執行
  `CREATE EXTENSION vector;`。缺少時,還原會直接告訴你。
- 用 Docker 時這些都已備好:映像檔內含 PostgreSQL 17 用戶端工具(在 `PATH` 上),它的 `database.backup.dir`
  (`/app/backups`)就是 `docker-compose.yml` 裡的 `folio-backups` volume。`docker compose exec` / `run` 的指令見
  [用 Docker 部署](deploy.zh-TW.md#備份)。

## 備份

```bash
uv run python main.py backup                       # 寫到 database.backup.dir(預設 backups/)
uv run python main.py backup --keep 7              # 寫完後只保留該目錄最新的 7 份
uv run python main.py backup --output /srv/b/folio.tar
```

| 選項 | 意思 |
|---|---|
| `--dir DIR` | 把 `folio-backup-<UTC 時間>.tar` 寫到 `DIR`,而不是 `database.backup.dir` |
| `--output FILE` | 就寫這個檔案(已存在的檔案絕不覆蓋) |
| `--keep N` | 寫完後,該目錄只保留最新的 `N` 份帶時間戳記的封存檔 |
| `--allow-running-jobs` | 即使有索引工作在跑也照樣備份(見下) |
| `--config-dir DIR` | 設定目錄,和伺服器相同 |

Folio 運作中也可以備份。結束代碼:`0` 已寫出、`1` 失敗(例如找不到 `pg_dump` 或它出錯)、
`2` 拒絕(前置條件不符,最後一行會說明原因)。

**一致性。** 資料庫是從同一個快照 dump 出來的:Folio 開一個 `REPEATABLE READ` 交易、匯出它的
快照交給 `pg_dump --snapshot`,manifest 裡的資料夾清單與已索引模型也從同一個快照讀出。
`storage/` 緊接著封存。Folio 只會新增或刪除儲存的檔案(從不原地改寫),所以封存檔最多多出一個
快照之後才上傳的檔案(無害),或少掉一個期間被刪除的檔案(manifest 會列出)。

**索引工作。** 有索引工作在等待或執行時,備份會被拒絕:正在寫入的 chunk 和檔案的索引紀錄在封存檔
裡會對不上。請等工作結束,或加上 `--allow-running-jobs`;manifest 會列出這些工作,還原後 Folio
啟動時會把它們標成中斷,主控台會對那些檔案提供 **Retry**。紀錄超過 15 分鐘沒有更新的工作,
表示原本的伺服器已經不在,不會擋住備份。

同一個目錄同時只會有一個備份在寫。

## 排程備份

```yaml
# config/database.yaml
database:
  backup:
    dir: "backups"          # 相對路徑 = 在 config/ 與 storage/ 旁邊
    enabled: true           # 伺服器每 interval_hours 小時備份一次(FOLIO_BACKUP_ENABLED)
    interval_hours: 24      # FOLIO_BACKUP_INTERVAL_HOURS
    keep: 7                 # 保留最新的 7 份帶時間戳記的封存檔(FOLIO_BACKUP_KEEP)
    pg_bin_dir: ""          # pg_dump / pg_restore 所在目錄;空白 = PATH
```

提交的 `config/database.yaml` 從 `FOLIO_BACKUP_ENABLED`(預設 `false`)、`FOLIO_BACKUP_INTERVAL_HOURS`(24)與
`FOLIO_BACKUP_KEEP`(7)讀取 `enabled`、`interval_hours` 與 `keep`,所以用 `.env` 就能開啟排程,Docker 也一樣。
`enabled: true` 時,伺服器在自己的 event loop 上執行備份。下一次備份的時間是 `dir` 裡最新封存檔
(不論是誰做的)的 `interval_hours` 小時之後,所以重啟不會漏掉也不會重複;`dir` 是空的時候,
第一次會在啟動兩分鐘後執行。有索引工作在跑時會等待,每 10 分鐘再試一次;等了 6 小時仍在跑,
就照樣備份並記錄這些工作。每次備份後,超過 `keep` 份的最舊時間戳記封存檔會被刪除。其他名稱的
檔案(`--output` 寫出的、你改過名的副本)絕不會被刪。某一輪失敗會記到 log,一小時後重試。

之所以內建在伺服器而不是交給 cron,是因為這樣在 Docker 和一般主機上行為一致、它知道索引工作
何時在跑,而且狀態會出現在健康檢查裡。如果你偏好 cron(例如要寫到另一台機器掛載的目錄),就維持
`enabled: false`,改用:

```cron
30 3 * * *  cd /opt/folio && uv run python main.py backup --keep 7 >> logs/backup.log 2>&1
```

不論哪種方式,`GET /health/detailed` 都有一個 `backup` 區塊:最新的封存檔(`name`、`created_at`、
`size_bytes`、`age_hours`);排程開啟時還有 `last_attempt_at`、`last_result`(`ok`、`failed`、
`waiting`)、`last_error`(只有錯誤種類,細節在伺服器 log)與 `next_run_at`。某一輪失敗,或最新
封存檔已經超過兩個間隔,這個區塊和整體狀態都會變成 `degraded`。

## 還原

1. 停止 Folio。只要還有其他連線連著資料庫,還原就會拒絕。
2. 先用這個 Folio 檢查封存檔,不會改動任何東西:

   ```bash
   uv run python main.py restore backups/folio-backup-20261114T035002Z.tar --check
   ```

3. 還原:

   ```bash
   uv run python main.py restore backups/folio-backup-20261114T035002Z.tar
   ```

4. 啟動 Folio。封存檔來自較舊的 Folio 時,啟動時的 migration 會像一般升級一樣把資料庫更新到最新。

還原的目標是 `DATABASE_URL` 指向的資料庫(不存在就建立)與 `storage/`(`FOLIO_STORAGE_ROOT`)。
要還原到別處,就只在那一個指令把 `DATABASE_URL` 和 `FOLIO_STORAGE_ROOT` 指過去。

在改動任何東西之前,它會檢查以下各項,不符就拒絕:

| 檢查 | 除非加上 |
|---|---|
| 封存檔本身:每個項目都是一般檔案、名稱安全(沒有絕對路徑、沒有 `..`、沒有連結)、列在 manifest 且 SHA-256 相符,而且 manifest 列的項目一個都不少 | 一律拒絕 |
| 封存檔來自較新的 Folio(不認得的 migration revision 或較高的版本) | `--allow-mismatch` |
| 向量是用和這個 Folio 不同的 embedding 模型或維度做的 | `--allow-mismatch`(之後要重新索引每個資料夾) |
| 資料庫已經有資料表 | `--force`:那些表會被刪除 |
| `storage/` 裡已經有資料夾 | `--force`:裡面的內容會被移到 `storage/.folio-work/before-restore-<時間>/`,不會刪除 |
| 還有其他連線連著資料庫 | 一律拒絕:請先停止 Folio |

embedding 模型的判斷:在設定頁面存過的設定會跟著資料庫回來並優先;否則以這個 Folio 的
`config/models.yaml` 為準。斷詞器不同只會警告:還原後請在每個資料夾執行 **Rebuild FTS**。

資料庫在單一交易裡還原(`pg_restore --single-transaction`),失敗時不會留下還原到一半的狀態。
`pg_restore` 比伺服器新時(例如 18 版工具配 PostgreSQL 15 伺服器),它一開頭會設定伺服器不認得的
參數,例如 17 版才有的 `SET transaction_timeout`,於是失敗。這時 Folio 改走 SQL:
`pg_restore --file=-` 接到 `psql --single-transaction -v ON_ERROR_STOP=1`(用 `pg_restore` 同目錄的
`psql`),只拿掉開頭那幾行伺服器沒有的參數的 `SET`。
動到資料庫之前,封存檔會先在 `storage/` 裡(`storage/.folio-work/restore-<時間>`)解開並驗證。`storage/` 本身
不會被改名或取代(在 Docker 裡它是 volume 的掛載點):原本的項目先移開,再把還原的項目移進來,全部在同一個
檔案系統上;任何一次移動失敗,已做的移動都會復原。dump 裡的 `vector` extension 與
`public` schema 項目會略過(前者事先建立,後者屬於資料庫擁有者),所以非 superuser 也能還原。

只還原你信任的封存檔:`pg_restore` 會執行 dump 裡的 SQL。

## 把 Folio 搬到另一台機器

在舊機器備份、複製封存檔、準備新機器(相同或更新的 Folio、相同的 embedding 模型與維度、一個裝好
pgvector 的空資料庫),執行 `main.py restore`,再啟動 Folio。只要新機器驗證的是同一個 MCP Gate
issuer、同一個 audience 的 token,原本的 token 都能繼續用。

## 匯出與匯入單一資料夾

`main.py export-folder` 把一個資料夾寫成封存檔;`main.py import-folder` 把它加到同一個或另一個
Folio,成為一個**新的**資料夾。可以用來把資料夾搬到另一台、給別人一份,或單獨留一份副本。

```bash
uv run python main.py export-folder --id 3                     # 用 id(GET /api/admin/folders 會列出)
uv run python main.py export-folder --owner <sub> --name docs  # 或用擁有者與名稱
uv run python main.py import-folder backups/folio-folder-docs-<time>.tar --owner <sub>
uv run python main.py import-folder <archive> --owner <sub> --check       # 只驗證
```

`folio-folder-<名稱>-<UTC 時間>.tar`(沒有 `--output` / `--dir` 時寫到 `database.backup.dir`)
裡有 `folder.json`(資料夾、檔案紀錄與索引紀錄)、`chunks.jsonl`(每個 chunk 的文字、metadata、
向量與關鍵字向量,原樣保存)、`files/` 下的檔案(已索引的檔案旁另有 `<file id>.view.json.gz`:
[chunk 檢視](console.zh-TW.md#chunk-檢視)用的解析後文件與各 chunk 位置),以及記錄 Folio 版本、embedding 模型與維度、
斷詞器、數量與每個項目 SHA-256 的 manifest。封存檔裡不會寫是誰的資料夾。匯出在單一交易中讀取,
資料夾有索引工作在跑時會拒絕。

`--owner` 是新資料夾的擁有者:那個人的 MCP Gate 使用者 id(token 的 `sub`),開放模式
(`auth.enabled: false`)則是 `console`。資料夾沿用原本的名稱,該擁有者已經有同名資料夾時改成
`<名稱>-2`、`-3`……;也可以用 `--name` 指定。每個檔案都會拿到新的 id,所以副本可以和原本的資料夾
並存;chunk 會改指向新的檔案與資料夾,不需要重新 embedding,搜尋結果和原本一樣。

向量只能配同一個 embedding 模型與維度使用。這個 Folio 用的是別的模型時,匯入會被拒絕;這時用
`--files-only` 只匯入資料夾與檔案、不含索引,再到 console 按 **Index** 用這個 Folio 的模型建立索引。
斷詞器不同只會警告:請對該資料夾執行 **Rebuild FTS**。比這個 Folio 新的版本匯出的封存檔會被拒絕。

匯入會解開到 `storage/.folio-work/`(在 `storage/` 裡,和資料夾在同一個磁碟上),先檢查每個項目,資料庫部分在單一交易裡寫入,並在交易提交前把檔案放到定位,所以匯入失敗
不會留下資料夾。Folio 執行中也可以匯入;執行中的伺服器快取的資料夾清單會在三分鐘內出現新資料夾。
只匯入你信任的封存檔。

### 在 console 裡

**Folders** 頁面上,資料夾那一列(以及資料夾自己的頁面)的 **Export** 按鈕會下載同一種封存檔;
**Import** 則把封存檔匯入。規則和命令列相同,差別在於:

- 只能匯出自己的資料夾,匯入的資料夾一定**屬於你**(目前登入的人;開放模式為 `console`)。請求裡的
  任何內容都不能指定別的擁有者。
- embedding 模型或維度不同時會拒絕並說明原因,同時提供 **Import files only, then index** 按鈕;
  console 會接著用這個 Folio 的模型為新資料夾建立索引。事先勾選 **Files only** 效果相同。
- 資料夾有索引工作在跑時匯出會被拒絕(409),請在 **Jobs** 等它跑完。
- 伺服器先寫好封存檔,瀏覽器再下載一次;沒人下載的匯出一小時後刪除。
- 上傳的檔案會串流寫到 `storage/.folio-work/console/` 下的暫存檔(Folio 在 `storage/` 裡的工作目錄,
  所以只要 `storage/` 可寫入就能用,例如 Docker 的 volume;備份不會包含它),一超過
  `database.backup.folder_import_max_mb`(預設 2048 MB)就拒絕。資料夾更大時請調高它,
  Folio 前面的反向代理也要一起調(例如 nginx 的 `client_max_body_size`)。不論結果如何,暫存檔都會刪除。

腳本可以用 `Authorization: Bearer <token>` 呼叫同樣的端點:

```bash
curl -s -X POST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:5039/api/admin/manage/folders/3/export
# → {"data": {"download_url": "/api/admin/manage/exports/<id>", "file_name": "folio-folder-docs-….tar", …}}
curl -s -H "Authorization: Bearer $TOKEN" -o docs.tar http://127.0.0.1:5039/api/admin/manage/exports/<id>
curl -s -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/x-tar" \
     --data-binary @docs.tar "http://127.0.0.1:5039/api/admin/manage/folders/import?name=docs-copy"
```

匯入的另一個參數是 `files_only=true`。拒絕時回傳 `{"detail": {"error": <code>, "error_description": …}}`,
code 為 `index_job_running`(409)、`embedding_mismatch`(409)、`newer_version`(409)、
`damaged_archive`(400)、`too_large`(413)或 `empty_upload`(400)。
