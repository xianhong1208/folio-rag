# Query rewriting (#17) — 2026-12-23 — `query-rewrite`

Folio at http://127.0.0.1:5149 (code `c9688c3` plus the rewriting code of commit `efadaeb`, which still had all five techniques), folder `folio_eval_golden_v1`; 3 runs per configuration, interleaved; weak = best rerank score below 0.95. MCP search with its defaults (top_k 10). Scores: mean over the runs, min–max in brackets when the runs differ. Models: embedding `intfloat/multilingual-e5-large`, rerank `mixedbread-ai/mxbai-rerank-base-v2`, llm `openai/gpt-oss-120b`.

## Decision

- **Shipped: `translate` (proposed default technique) and `rewrite`.** On the hard set
  translate lifts R@5 from 0.915 to 0.966 (+3 of 59 questions: hard-011, hard-035, hard-039)
  and MRR@10 from 0.848 to 0.899; on the golden set R@5 goes from 0.976 to 0.981 (q059) and
  nothing drops. rewrite gains one hard question (hard-039) and changes nothing on the golden
  set. All five questions are Chinese questions about English documents, which the reranker
  scored below 0.95; translation is what they lacked.
- **Dropped:** `rewrite_fuse` (the same numbers as `rewrite`), `multi_query` (gained one
  question in two runs of three, lost it in the third; 3.2 s p50 when it fires) and `hyde`
  (no gain).
- **Threshold 0.95:** from the rewriting-off run, the highest cutoff below which only searches
  that missed the answer fall: hard set 3 of 59 answerable questions (all three misses), golden
  set 1 of 185 answerable (a miss) plus 2 of 20 unanswerable. At 0.99 one hard question that
  was already answered would fire too.
- **Noise:** with rewriting off, the three runs gave identical scores on both sets (the
  embedding and rerank models are deterministic; the MCP search path has no result cache).
  LLM calls are not cached (temperature 0; multi_query still varied). Latency moved by up to
  ±20 ms p50 between runs on the shared host.
- **Cost:** when the weak branch fires, translate adds about 1.5 s (p50 1.9 s against 0.41 s);
  the golden set's overall p50 stays within the run-to-run spread (441 → 447 ms).

## golden set

| configuration | R@5 | R@10 | MRR@10 | nDCG@10 | fired (answerable) | LLM errors | latency p50 ms | p95 ms | fired p50 ms | fired p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.976 | 0.981 | 0.939 | 0.938 | 0/205 (0) | 0 | 441 (433–455) | 566 (548–575) | — | — |
| rewrite | 0.976 | 0.981 | 0.939 | 0.938 | 3/205 (1) | 0 | 448 (434–466) | 591 (572–621) | 2312 (2140–2447) | 2552 (2536–2565) |
| rewrite_fuse | 0.976 | 0.981 | 0.939 | 0.938 | 3/205 (1) | 0 | 445 (432–453) | 580 (521–623) | 2202 (2137–2256) | 2511 (2404–2622) |
| multi_query | 0.976 | 0.981 | 0.939 | 0.938 | 3/205 (1) | 0 | 435 (418–450) | 571 (536–604) | 3579 (3242–3893) | 4243 (3945–4486) |
| hyde | 0.976 | 0.981 | 0.939 | 0.938 | 3/205 (1) | 0 | 440 (426–458) | 606 (572–660) | 2856 (2814–2916) | 3143 (2894–3334) |
| translate | 0.981 | 0.987 | 0.944 | 0.943 | 3/205 (1) | 0 | 447 (425–469) | 592 (539–650) | 1925 (1878–1987) | 1985 (1978–1990) |

- translate: first hit better on q059 (-→1); worse on none (run 1, rank off→on)

## hard set

| configuration | R@5 | R@10 | MRR@10 | nDCG@10 | fired (answerable) | LLM errors | latency p50 ms | p95 ms | fired p50 ms | fired p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.915 | 0.932 | 0.848 | 0.858 | 0/59 (0) | 0 | 412 (406–423) | 492 (472–506) | — | — |
| rewrite | 0.932 | 0.949 | 0.865 | 0.875 | 3/59 (3) | 0 | 412 (394–423) | 703 (632–759) | 2083 (2032–2160) | 2516 (2484–2573) |
| rewrite_fuse | 0.932 | 0.949 | 0.865 | 0.875 | 3/59 (3) | 0 | 400 (392–412) | 796 (706–966) | 2181 (2043–2445) | 2238 (2077–2476) |
| multi_query | 0.927 (0.915–0.932) | 0.944 (0.932–0.949) | 0.852 (0.848–0.854) | 0.864 (0.858–0.866) | 3/59 (3) | 0 | 428 (400–476) | 816 (770–842) | 3229 (2834–3773) | 3765 (3051–4257) |
| hyde | 0.915 | 0.932 | 0.848 | 0.858 | 3/59 (3) | 0 | 409 (398–415) | 759 (704–792) | 2772 (2710–2805) | 2973 (2824–3063) |
| translate | 0.966 | 0.983 | 0.899 | 0.909 | 3/59 (3) | 0 | 445 (430–462) | 732 (684–781) | 1887 (1847–1912) | 1976 (1906–2043) |

- rewrite: first hit better on hard-039 (-→1); worse on none (run 1, rank off→on)
- rewrite_fuse: first hit better on hard-039 (-→1); worse on none (run 1, rank off→on)
- multi_query: first hit better on hard-039 (-→3); worse on none (run 1, rank off→on)
- translate: first hit better on hard-011 (-→1), hard-035 (-→1), hard-039 (-→1); worse on none (run 1, rank off→on)

## Weak-branch rewrites (hard set, run 1)

<details><summary>rewrite: 3 fired</summary>

- hard-011: kept rewrite, rank -; 公司配發的筆記型電腦若遺失，需在多長時間內向資訊技術部報告？
- hard-035: kept rewrite, rank -; 請說明文件中所提供的密碼範例（隨機字元序列）的具體格式與內容
- hard-039: kept rewrite, rank 1; 防災包內盒裝食品應如何儲存？

</details>

<details><summary>rewrite_fuse: 3 fired</summary>

- hard-011: kept merged, rank -; 若公司配發的筆記型電腦遺失，需在多少工作日內通報資訊科技部門？
- hard-035: kept merged, rank -; 請問文件中的密碼範例（隨機字元序列）如何呈現？
- hard-039: kept merged, rank 1; 防災包中盒裝食品應如何儲存與管理？

</details>

<details><summary>multi_query: 3 fired</summary>

- hard-011: kept fused, rank -; 公司筆記型電腦遺失應於何時向資訊部門報告 / 若企業配發的筆電遺失，需要在多少時間內通知資訊技術支援單位 / 員工遺失公司提供之筆記本電腦後，必須於多長期限內通報IT服務中心
- hard-035: kept fused, rank -; 密碼示例的隨機字元序列是什麼樣子？ / 請問密碼範本中所顯示之亂數字符如何呈現？ / 想了解文件內提供的密碼範例其亂碼形式為何？
- hard-039: kept fused, rank 3; 防災套件中之盒裝食品之存放方式為何 / 如何於緊急救援箱內妥善保存預先封裝之糧食 / 在防災備品袋中，應以何種方法管理與儲存盒式餐點

</details>

<details><summary>hyde: 3 fired</summary>

- hard-011: kept merged, rank -; 若發現公司配發的筆記型電腦遺失，須在當天或最遲 24 小時內向資訊服務部（IT）報備；同時需完成《資產遺失通報表》說明遺失時間、地點及相關資料情況，以利即刻啟動遠端凍結與後續調查程序。
- hard-035: kept merged, rank -; 根據《資訊安全政策》第五節，我們建議使用以下格式作為密碼範例：「**A9f$3kL!z2Qx7@bR**」。此字串結合大小寫英文字母、數字及特殊符號，總計 16 個字符，可滿足公司的密碼強度需求。
- hard-039: kept first, rank -; 在防災包中，所有盒裝食品必須先確認有效日期，然後使用防潮密封袋個別包裝，外部貼上編號及內容說明牌，以利迅速辨識和補充。建議按「常用→不常用」的順序將即食麵、罐頭、營養條等輕重適中的箱式餐點平整堆疊，最上層保留近期需用之品項，下層則依保存期限

</details>

<details><summary>translate: 3 fired</summary>

- hard-011: kept merged, rank 1; How soon should I report a missing corporate laptop to the information technology department?
- hard-035: kept merged, rank 1; What does the gibberish string in the password example look like?
- hard-039: kept merged, rank 1; How should box‑packaged food in an emergency kit be stored?

</details>
