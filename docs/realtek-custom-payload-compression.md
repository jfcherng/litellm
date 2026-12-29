# Realtek Custom Request Payload Compression

這份文件說明本 fork 新增的 per-model request body 壓縮功能。設定的 key 是 `rtk_payload_compression` 與選用的 `rtk_payload_compression_dict`，放在 deployment 的 `litellm_params` 內，用來標示這是 RTK fork 的專有功能。支援 zstd 訓練字典（trained dictionary）與 gateway 回傳 428 時的自動退回機制。

## 背景

`litellm -> nginx` 是跨機房鏈路，大型 JSON request body（常見 1.5-3 MB）會因為封包遺失而嚴重拖慢請求。這個功能讓 litellm 在送出前依 model 設定壓縮 request body，由後端支援相同 `Content-Encoding` 的接收端（例如 nginx sidecar `tiny-gateway`）解壓縮。

預設關閉，沒有設定 `rtk_payload_compression` 的 model 行為完全不變。

## 設定方式

在 `model_list` 的 deployment 的 `litellm_params` 裡加上 `rtk_payload_compression`：

```yaml
model_list:
  - model_name: deepseek-ai/DeepSeek-V4.1-Flash
    litellm_params:
      litellm_credential_name: ctcai-vllm
      model: hosted_vllm/deepseek-ai/DeepSeek-V4.1-Flash
      api_base: http://nginx-dsv4p1-svc.ctcsoc-gpu-model-prod.svc.cluster.local./v1
      rtk_payload_compression: zstd        # 預設 zstd level 3
      rtk_payload_compression_dict: deepseek-v1   # 選用，字典名稱或 sha256
    model_info:
      mode: chat
```

舊的頂層設定位置與舊名稱 `payload_compression` 已不再讀取，必須移到 `litellm_params.rtk_payload_compression`。`rtk_payload_compression_dict` 同樣只讀 `litellm_params` 內的值。

### 支援的值

| 值 | 意義 |
|---|---|
| `null` / 未設定 / `""` / `none` | 不壓縮（預設） |
| `gzip` | gzip，level 1 |
| `gzip:<level>` | gzip，level 0-9 |
| `zstd` | zstd，level 3 |
| `zstd:<level>` | zstd，level 1-22 |

解析規則：

- strip 空白、轉小寫
- `<level>` 接受十進位非負整數，寫法會正規化，例如 `" ZSTD:05 "` -> `"zstd:5"`
- 非法值（codec 錯誤、level 超出範圍、負數、非字串）丟 `ValidationError`

### zstd 字典設定

`litellm_params.rtk_payload_compression_dict` 可設定字典名稱或 sha256 參照：

| 值 | 意義 |
|---|---|
| `null` / 未設定 / `""` / `none` / `null` | 不使用字典，plain zstd（預設） |
| `sha256:<64 hex>` | 使用 raw 字典檔 bytes sha256 相同的字典 |
| `<64 hex>` | 同上，正規化為 `sha256:<lowercase 64 hex>` |
| 其他非空字串 | 字典名稱，執行時透過 `manifest.json` 解析成 sha256 |

正規化規則：

- strip 空白，空字串、`none`、`null`（不分大小寫）-> `None`
- `sha256:` 開頭但 hex 不是 64 字元，或非字串 -> `ValidationError`
- sha256 參照一律轉小寫並補上 `sha256:` 前綴，例如大寫 hex、裸 64 hex 都會正規化
- 字典設定只對 `rtk_payload_compression` 的 `zstd` codec 生效。若 codec 是 `gzip`，字典設定會被忽略並記一次 warning，不會讓既有設定壞掉
- `Deployment`、`LiteLLMParams`、`updateDeployment`、`ModelParams`、`ConfigYAML` 都會驗證與正規化此欄位
- `rtk_payload_compression_dict` 會加入 `ProviderConnection`，不會被當成 provider optional param 送進 request body
- client 傳入的同名 kwarg 會由 `shaping.py` 移除，deployment 未設定時也會移除 metadata 內殘留的 key

## 改動檔案

所有解析、型別與壓縮邏輯集中在單一新檔案，上游檔案只保留必要且明確的 hook。

### 新增

- `litellm/rtk_payload_compression.py`
  - `parse_rtk_payload_compression()`
  - `normalize_rtk_payload_compression()`、`normalize_rtk_payload_compression_dict()`、`normalize_rtk_payload_compression_litellm_params()`
  - `apply_rtk_payload_compression_to_metadata()`
  - `parse_rtk_zstd_dict_header()`
  - `RtkPayloadCompression`、`RtkPayloadCompressionDict`
  - `compress_request_body()`、`compress_request_body_result()`
  - `compress_request_body_for_litellm_params()`、`compress_request_body_result_for_litellm_params()`
  - `post_request_with_rtk_compression_async()`、`post_request_with_rtk_compression_sync()`
  - gzip / zstd 實作與 fallback
  - 字典目錄掃描、manifest 解析、`ZstdDict` / digested dict 快取
  - 428 fallback 重試、冷卻狀態、Prometheus metrics、fallback log

### 修改

- `litellm/types/router.py`
  - `GenericLiteLLMParams` 增加 `rtk_payload_compression: RtkPayloadCompression = None` 與 `rtk_payload_compression_dict: RtkPayloadCompressionDict = None`，因此 `LiteLLM_Params` 與 `updateLiteLLMParams` 都會驗證並正規化這兩個欄位
  - `LiteLLMParamsTypedDict` 增加 `rtk_payload_compression` 與 `rtk_payload_compression_dict`
  - `Deployment`、`updateDeployment`、`DeploymentTypedDict` 不再接受頂層 `payload_compression`
- `litellm/types/litellm_params.py`
  - `ProviderConnection` 增加 `rtk_payload_compression_dict`，讓這個 key 被視為 LiteLLM 專用參數，不會被送進 provider request body
- `litellm/proxy/_types.py`
  - `ModelParams` 的 `litellm_params` validator 只呼叫 `normalize_rtk_payload_compression_litellm_params()`，實際正規化邏輯留在 rtk 模組
  - `ConfigYAML` 透過 `ModelParams` 取得相同驗證；`/config/update` 與 JSON schema 都會認識這些欄位
- `litellm/router_rust/invoke/shaping.py`
  - `update_kwargs_with_deployment()` 只呼叫 `apply_rtk_payload_compression_to_metadata()`；把兩個設定寫入 metadata、移除殘留 key 與 client 同名 kwarg 的邏輯都在 rtk 模組
- `litellm/llms/custom_httpx/llm_http_handler.py`
  - `BaseLLMHTTPHandler._make_common_async_call()` 與 `_make_common_sync_call()` 只把原本的壓縮呼叫加 post 換成 `post_request_with_rtk_compression_async()` / `post_request_with_rtk_compression_sync()`，並傳入 `request_data` 供圖片比例快速偵測
  - 壓縮、送出、428 `unknown_dictionary` 偵測、plain zstd 重送、fallback metric / log 與冷卻狀態全部集中在 rtk 模組，上游 handler 沒有新增 helper 方法或分支邏輯

## 設計

### 資料流

1. Router 載入 config 時，deployment 會經過 `Deployment(...)` 與 `LiteLLM_Params` Pydantic 驗證與正規化，`rtk_payload_compression` 存在 `litellm_params` 內。
2. `update_kwargs_with_deployment()` 把正規化後的設定寫入 request metadata：
   - key 為 `_rtk_payload_compression`
   - metadata bucket 沿用既有規則（`metadata` 或 `litellm_metadata`）
   - deployment 未設定時會移除該 key，避免 retry / fallback 殘留
3. `BaseLLMHTTPHandler` 的 async / sync 共同呼叫點從 `litellm_params` 的 metadata 取出設定，序列化 JSON body 後壓縮，再把新的 headers / body 交給 `AsyncHTTPHandler.post()` / `HTTPHandler.post()`。
4. `AsyncHTTPHandler` 既有邏輯會把 bytes 放到 `content=`，`Content-Length` 由 httpx 依壓縮後長度重新計算。
5. retry 迴圈每輪都重新從目前的 `data` 產生 body，因此 retry 時 provider transform 產生的新 body 也會被壓縮。

### 為什麼使用 metadata 傳遞

若要把設定沿著 `shaping -> main -> get_litellm_params -> litellm_params -> http_handler` 顯式傳遞，需要額外修改 `main.py`、`get_litellm_params.py`、`types/utils.py`、`http_handler.py`。改用 litellm 既有的 request metadata 通道後，上游改動集中在少數檔案，同時保留 Pydantic 驗證與 schema 支援。

### 為什麼不使用 monkey patch

先前曾評估把所有 hook 用 runtime monkey patch 集中在單一檔案，但這種做法依賴私有函式名稱與 Pydantic 內部結構，且 import hook 與動態 Pydantic field 注入在上游重構後可能靜默失效。目前版本改用明確的 import 與呼叫點：日後 merge upstream 時衝突會直接顯示在 diff，型別檢查或測試也會直接抓到。

## 壓縮行為

只有以下條件全部成立才會壓縮：

- model 的 `litellm_params` 有設定合法的 `rtk_payload_compression`
- body 類型是 `str` / `bytes`
- `Content-Type` 包含 `json`
- 原本沒有 `Content-Encoding`
- 原始 body >= 1024 bytes
- 壓縮後大小小於原始大小

壓縮成功時：

- 移除 `Content-Length`、`Transfer-Encoding`
- 設定 `Content-Encoding: gzip` 或 `zstd`
- 保留其他 headers（含 `Content-Type`）

邊界情況：

- zstd 後端使用 Python 3.14 的 `compression.zstd`，否則使用 `backports.zstd`
- zstd 後端不可用時記錄 warning，fallback 到 gzip level 1，並將 `Content-Encoding` 改為 `gzip`
- 其他壓縮失敗時記錄 warning 並送出未壓縮 body
- 小 body、非 JSON、已有 `Content-Encoding`、壓縮後沒有變小的 body 都原樣送出
- client 傳入的 `rtk_payload_compression` 與 `rtk_payload_compression_dict` 會被 `shaping.py` 移除，不會洩漏到 provider request body
- metadata 中的 `_rtk_payload_compression` 與 `_rtk_payload_compression_dict` 不會進入 provider request body；但若 callback 或 tracing 會序列化完整 metadata，可能看到這些內部 key

### 同步與非同步壓縮路徑

async handler 只在需要且值得時把壓縮工作移出 event loop：

- model 未設定 `rtk_payload_compression` 時直接同步回傳，不經過 executor
- body 的 UTF-8 byte 長度小於 `RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES`（預設 `65536` bytes）時，同步在 event loop 執行壓縮（小 body 的壓縮時間通常只有數 ms，避免 thread hop 與排程成本）
- body 大於等於門檻時，丟到每個 worker process 專用的 bounded `ThreadPoolExecutor`（`max_workers=1`，thread 名稱前綴 `litellm-rtk-compress`），避免使用預設 unbounded executor 造成 thread 超賣；同一 worker 的壓縮並行度與原本同步路徑相同，但 event loop 保持可回應
- `RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES` 為 `0` 時，所有非空 body 都走 async thread。空白值使用預設；非整數或負數記錄一次 warning 後使用預設值
- 428 fallback 重送 plain zstd 時也套用相同門檻與 bounded executor
- sync handler（`*_sync`）維持原本同步路徑

### 圖片主導 payload 的自動 zstd 等級

已壓縮的圖片（JPEG/PNG/WebP）轉成 base64 放進 JSON 後，zstd 只能把 base64 的膨脹收回去（約 1.33–1.44x），提高 zstd level 幾乎不會多壓到 bytes，卻會大幅增加 CPU（實測 2.9MB PNG base64：level 2 約 6ms / 1.33x，level 3 約 36ms / 1.36x，level 5 約 72ms / 1.41x）。

因此 zstd 壓縮前會先做便宜的文字掃描估算 base64 圖片佔比，不解析 JSON：

- 支援 OpenAI 風格的 data URI：`data:image/<mime>;base64,<base64>`
- 支援 Anthropic 風格的 base64 image block：`"media_type":"image/..."` 之後接 `"data":"<base64>"`
- base64 圖片 bytes 佔 raw body 比例 `>= 40%` 時，effective zstd level 會降為 `min(configured_level, 2)`；設定本來就是 `zstd:1` 時維持 1，不會被調高
- 未達門檻、沒有圖片、或 codec 是 gzip 時，維持原本設定的 level
- 降到 level 2 只影響該次壓縮的等級；字典、`x-rtk-zstd-dict` header、428 fallback retry 與 metrics 行為不變
- HTTP handler 會把序列化前的 request `data`（有 `messages` 的 chat request）一起傳進壓縮流程；`_base64_image_bytes_from_request_data()` 只走訪 `messages[].content` 的 blocks，直接對已解碼的 image string 取 `len()`，不掃 raw JSON，而且累積到 `len(raw) * 0.4` 就提早返回（門檻只需過或不過，不需要精確總和）。代表性 payload 實測約 4–14µs，較掃 raw bytes 的 1.2–7.5ms 快 240–530 倍
- 若沒有 request data（例如 `signed_json_body`、直接呼叫 helper）：body <= 64KiB 時仍用 `_base64_image_bytes()` 精確掃描（小 body 成本很低）；body > 64KiB 時改用 `_estimate_image_heavy_raw()` 抽樣估計：在 body 均勻取 32 個 256-byte window，window 內非 base64 字元 <= 2 個就算純 base64 window，以純 window 比例估計圖片佔比（O(1) 不隨 body 大小成長，實測約 15µs，比精確掃快 86–417 倍）
- 兩條路徑都以 `_RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_MIN_RATIO = 0.4`（單一浮點數）比較門檻。抽樣估計在 40% 邊界附近可能翻面，但只影響選 level 2 或原設定，不影響壓縮正確性

### Shadow chunk byte-hit-rate 量測

在正式做 gateway-side chunk 去重之前，可用 shadow mode 只計算 chunk hash 與潛在 hit rate，不改 wire protocol、不新增 header、也仍照原本方式壓縮送出。由環境變數控制（預設關閉）：

| 環境變數 | 預設 | 說明 |
|---|---|---|
| `RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED` | 關閉 | 設為 `1` / `true` / `yes` / `on` 啟用 |
| `RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES` | `65536` | 固定 chunk 大小；從 raw body 起點切，最後一塊可小於此值 |
| `RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES` | `67108864` (64 MiB) | 每個 worker process 的模擬 LRU cache 容量（以 raw chunk bytes 計） |
| `RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH` | 未設定 | 選用；設定後每個 worker 會把每次請求的 chunk hash 清單 append 到 `<path>.<pid>.jsonl`，供離線模擬共享 cache 與不同容量 |

量測方式：

- 只對 `rtk_payload_compression: zstd*` 且 raw body >= chunk 大小的請求量測；`force_plain` 重試不重複計數
- 對每個 chunk 算 blake2b-128 hash，維護 per-worker LRU hash set（只存 hash 與長度，不存 chunk 內容）；hash 已在 set 內算 hit bytes，否則算 miss bytes 並加入 LRU，超過容量時淘汰最舊項目
- 每 60 秒（且該 worker 有請求進來時）透過 warning log 輸出 `RTK_SHADOW_STATS {json}`，包含 `pod`、`pid`、`requests`、`total_bytes`、`hit_bytes`、`miss_bytes`、`hit_rate_bytes`、`chunk_hits`、`chunk_misses`、`hit_rate_chunks`、`cache_bytes`、`cache_chunks`、`cache_cap_bytes`、`chunk_bytes`、`evictions`、`last_model`、`ts`
- 每個 uvicorn worker 各自獨立統計，pod/worker 重啟後重新累計；要估全體請彙整各 pod 每個 pid 的最新一行 snapshot 再相加
- 設定 `RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH` 時，每個 worker 會另開 `<path>.<pid>.jsonl`，每行一筆請求：`{"ts":..., "pod":..., "pid":..., "model":..., "raw_bytes":..., "chunks":[[<32 hex blake2b-128>, <size>], ...]}`；只記 hash 與大小，不記內容，可在蒐集後離線合併多個 worker/pod 模擬共享 LRU 與不同 cache 容量
- 量測本身有 hash 成本：實測 blake2b-128 約 1 GB/s（1 MB body 約 1 ms、3 MB 約 3 ms），且跑在原本的壓縮路徑/async executor 內；不影響輸出內容

### 字典標頭協定

litellm 與 gateway（`tiny-gateway`）共用 request header `x-rtk-zstd-dict`（HTTP header 不分大小寫）：

| 值 | 意義 |
|---|---|
| 未出現 / 空字串 / `none`（不分大小寫） | 不使用字典，plain zstd |
| `sha256:<64 hex>` | 使用 raw 字典檔 bytes sha256 相同的字典 |

litellm 送出時一律寫小寫 `sha256:<64 hex>`。接受裸 64 hex 與大寫寫法並正規化，例如 `ABCD...` -> `sha256:abcd...`。只有當 body 真的用字典壓縮成功時才會加上這個 header；壓縮被跳過、plain zstd、或 gzip 都不會加。既有的 `x-rtk-zstd-dict` header 在 plain 壓縮時會被移除。`tiny-gateway` 不會 strip 這個 header，會讓它隨 request 繼續往下送。gateway 遇到未知字典回 HTTP 428 與 response header `X-RTK-Error-Code: unknown_dictionary`，header 格式錯誤則回 400 `X-RTK-Error-Code: invalid_dictionary_header`。

### 字典目錄與 manifest

字典目錄由環境變數 `RTK_ZSTD_DICT_DIR` 指定，預設 `/etc/rtk-zstd`。每個 process 首次用到字典設定時掃描目錄一次，讀入 regular `*.dict` 檔並計算 raw file bytes 的 sha256，以 `sha256:<hex>` 為 key，之後永久快取不再重讀。`manifest.json` 是選用的，schema 如下：

```json
{
  "version": 1,
  "dicts": [
    {
      "name": "deepseek-v1",
      "sha256": "<64 hex>",
      "size": 524288,
      "dict_id": 12345,
      "level": 6,
      "trained_at": "2026-12-28",
      "ratio": 0.49
    }
  ]
}
```

`ratio` 的語意是壓縮後大小除以原始大小（compressed bytes / raw bytes），與 `_utils/rtk-zstd-dicts/train_dict.py` 寫入的值一致，例如 `0.49` 表示壓縮後約為原始大小的 49%。litellm 不讀取這個欄位，僅作為 manifest 資訊保留。

本 fork 的標準字典大小為 512 KiB（`524288` bytes，`_utils/rtk-zstd-dicts/train_dict.py` 的預設 `--dict-size`）。litellm / tiny-gateway 的載入器依 sha256 與 manifest 載入，不寫死字典大小；`manifest.json` 的 `size` 與實際 `.dict` 檔案大小需一致。

- 設定的值是 sha256 形式時，直接依 sha256 找對應的 `.dict` 檔，不需要 manifest。manifest 不存在時，sha 形式的設定仍可運作
- 設定的值不是 sha256 形式時，視為字典名稱，透過 manifest 的 `name` 解析成 sha256，再載入該 sha256 的 `.dict` 檔
- manifest 不是合法 JSON、`version` 不是 1、`dicts` 結構錯誤或 sha256 格式錯誤，都視為不可用，退回 plain zstd 並記一次 warning
- 檔案不存在、目錄不存在、manifest 查不到名稱、字典檔內容不是合法 zstd 字典，都退回 plain zstd 並記一次 warning，不會讓 request crash
- warning 以設定的 key 去重，同一個設定只記一次

目錄快照（包含 manifest 解析結果與每個字典檔的 raw bytes）每個 process 只載入一次並永久快取：

- 第一次有用到字典設定的 request 時掃描 `RTK_ZSTD_DICT_DIR` 一次，讀入所有 regular `*.dict` 與 `manifest.json`，之後永久放在記憶體
- 後續 request 直接使用快取，不會再 `scandir` / `stat`、`read_bytes()` 或重算 sha256
- 字典檔在 process 執行期間被替換、新增或刪除都不會生效；要套用新字典必須重啟 process（litellm worker）或做 rollout
- 目錄不存在、manifest 損壞、字典檔缺失等失敗結果同樣會被永久快取，修復後需重啟 process 才會重新載入
- 每個 worker process 各自載入一份快照，process 之間不共享

### 預先消化字典（pre-digested）

壓縮時使用預先消化過的字典，避免每個 request 重新計算：

```python
zd = ZstdDict(dict_bytes)
dig = zd.as_digested_dict
compressed = zstd.compress(raw, level, zstd_dict=dig)
```

`ZstdDict` 依字典 sha256 快取，digested dict 依 `(sha256, level)` 快取，兩者都在 process 生命週期內永久重用。字典檔與 manifest 由上述一次性目錄快照快取，因此同一個字典與 level 的 request 不會重複讀檔、重算 sha256 或重複 digest。

### 428 fallback 與冷卻

只有同時符合下列條件才觸發 fallback：

- 第一個 response 是 HTTP 428
- response header `X-RTK-Error-Code` 等於 `unknown_dictionary`
- 原本的 request 確實用字典壓縮並帶了 `x-rtk-zstd-dict`

處置方式：

- 以相同 request data 與相同 zstd level 重送一次 plain zstd，不帶 `x-rtk-zstd-dict`。client 不會看到內部 428
- 400（包含 `invalid_dictionary_header`）不重試；428 但 error code 不是 `unknown_dictionary` 也不重試
- 若重試也失敗，就照一般錯誤路徑往外傳
- 收到字典 428 後，把 `(字典 sha256, model group 或 model)` 標記為冷卻中，冷卻秒數由 `RTK_ZSTD_DICT_COOLDOWN_SECONDS` 控制，預設 60 秒
- 冷卻期間該 model 直接送 plain zstd，不加 `x-rtk-zstd-dict`，並累加 cooldown skip counter
- 冷卻狀態存在 process 記憶體，各 worker / pod 各自計算

### Metrics 與 log

Prometheus metrics 透過 `prometheus_client` 註冊到預設 `REGISTRY`，由 litellm 既有 `/metrics` 端點輸出。`prometheus_client` 未安裝時所有 metrics 都是 no-op；重複 import 不會產生 duplicate registration error：

| Metric | Labels |
|---|---|
| `litellm_rtk_zstd_dict_requests_total` | `model`、`mode`（`dict` 或 `plain`） |
| `litellm_rtk_zstd_dict_fallback_total` | `model`、`reason`（`unknown_dictionary`） |
| `litellm_rtk_zstd_dict_fallback_retry_success_total` | `model` |
| `litellm_rtk_zstd_dict_fallback_retry_failure_total` | `model` |
| `litellm_rtk_zstd_dict_cooldown_skips_total` | `model` |

`model` label 取低基數值：優先用 request metadata 的 `model_group`，否則用 deployment model 名稱，都沒有時是 `unknown`。

fallback 發生時會記 warning，內容包含 request / litellm_call_id（若可取得）、model label、字典 sha256、reason、retry 結果。missing / corrupt / unresolvable 的字典設定也會記 warning，同一個 key 只記一次。log 不會包含 prompt 或 request body 內容。

### 安全性與隱私

- 字典檔視為本地受信任設定，只掃描 `RTK_ZSTD_DICT_DIR` 下的 regular `*.dict` 檔。manifest 的 `name` 只用來查表，不會被當成檔案路徑，沒有 path traversal 問題
- 送給 gateway 的 header 只有字典 sha256，不會傳送字典內容。litellm 與 gateway 兩邊必須部署相同的字典檔
- 壓縮是為了降低 `litellm -> nginx` 跨機房鏈路傳輸量。字典本身可能帶有訓練語料的片段，部署時要依語料敏感度控管字典檔權限與分發範圍
- metrics label 避免使用會高基數的值。warning log 不記錄 prompt / body，但 request 的 sha256 與 model 名稱會被記錄

## 驗證項目

- `Deployment`、`updateDeployment`（巢狀 `litellm_params`）、`ModelParams`、`ConfigYAML` 接受 `zstd`、`zstd:5`、`gzip`、`gzip:6`、`" ZSTD:05 "`（正規化為 `zstd:5`）、空字串 / `none` / `null`（`None`）
- `rtk_payload_compression_dict` 在上述 model class 接受字典名稱、裸 64 hex、大寫 sha256、`sha256:<64 hex>`，並正規化為小寫 `sha256:<hex>`，空字串 / `none` / `null` 為 `None`
- 上述 model class 都拒絕 `lz4`、`zstd:0`、`zstd:23`、`gzip:10`、`gzip:`、非字串，以及格式錯誤的 sha256 字典參照，丟 `ValidationError`
- 頂層的 `rtk_payload_compression`、`rtk_payload_compression_dict` 或舊名稱 `payload_compression` 不會觸發壓縮
- `rtk_payload_compression` 與 `rtk_payload_compression_dict` 不會被當成 provider optional param 送出
- `x-rtk-zstd-dict` 只在字典壓縮成功時出現，plain zstd / gzip / 跳過壓縮都不會出現
- 用訓練字典壓縮後可解回與原始 JSON 完全一致的 bytes
- 字典目錄不存在、字典檔不存在、manifest 查不到名稱、manifest 損壞、字典檔內容損壞時都退回 plain zstd，不 crash，warning 只記一次
- `ZstdDict` 與 digested dict 有快取，同一字典同一 level 不會重複 digest
- 同一個 process 內多次字典壓縮只會讀取、hash、digest 字典檔一次；之後目錄或字典檔被替換也不會重載（需重啟 process 或 rollout 才會載入新字典）
- 428 `unknown_dictionary` 會重試一次 plain zstd，client 拿到第二次的 200，重試 body 不帶 `x-rtk-zstd-dict` 且可解回原始 JSON
- 400 `invalid_dictionary_header` 不重試，428 但 error code 不是 `unknown_dictionary` 也不重試
- 第一次 fallback 後進入冷卻，下一個 request 直接送 plain zstd 並累加 cooldown skip counter
- fallback / retry success / retry failure / cooldown skip 的 metrics 與 warning log 欄位正確，log 不含 prompt / body
- shaping 會把 `rtk_payload_compression_dict` 寫入 metadata，deployment 未設定時移除殘留 key，並移除 client 傳入的同名 kwarg
- 解壓縮後的 JSON 與原始 request 一致
- provider request body 沒有 `rtk_payload_compression`、`rtk_payload_compression_dict` 或 metadata 欄位洩漏
- streaming（SSE）request 的 request body 正確壓縮，streaming response 正常
- sync `router.completion()`、async `router.acompletion()` 都正常
- 壓縮請求之後再送未設定的 model，不會沿用前一個請求的設定

## 限制與待辦

- 目前僅涵蓋走 `BaseLLMHTTPHandler._make_common_async_call()` / `_make_common_sync_call()` 的 provider 路徑；目標的 `hosted_vllm` 使用此路徑
- 接收端必須支援對應的 `Content-Encoding`（gzip / zstd）與 `x-rtk-zstd-dict` 字典協定；後端 nginx sidecar `tiny-gateway` 需同步支援字典查詢、428 `unknown_dictionary` 與 400 `invalid_dictionary_header`
- 設定存在 `litellm_params` JSON 內，動態 DB 模型管理可隨既有的 `litellm_params` 欄位保存，未新增 migration
- image 內需安裝 `backports.zstd`（Python 3.14 以下）才能使用 zstd；未安裝時會 fallback 成 gzip level 1
- 冷卻狀態只存在單一 process 內，重啟或不同 worker 不會共享；若需要跨 worker 一致需另行處理
- 字典目錄需由部署環境提供（例如 ConfigMap / volume），litellm 不負責下載或更新字典檔
- 字典檔於 process 首次使用時載入一次並永久快取；更新字典需重啟 litellm worker（rollout），載入失敗的結果也會被快取，修復後同樣需重啟
