# Realtek Custom Request Payload Compression

這份文件說明本 fork 新增的 per-model request body 壓縮功能。

## 背景

`litellm -> nginx` 是跨機房鏈路，大型 JSON request body（常見 1.5–3 MB）會因為封包遺失而嚴重拖慢請求。這個功能讓 litellm 在送出前依 model 設定壓縮 request body，由後端支援相同 `Content-Encoding` 的接收端（例如 nginx sidecar `tiny-gateway`）解壓縮。

預設關閉，沒有設定 `payload_compression` 的 model 行為完全不變。

## 設定方式

在 `model_list` 的 deployment 頂層加上 `payload_compression`：

```yaml
model_list:
  - model_name: deepseek-ai/DeepSeek-V4.1-Flash
    payload_compression: zstd        # 預設 zstd level 3
    litellm_params:
      litellm_credential_name: ctcai-vllm
      model: hosted_vllm/deepseek-ai/DeepSeek-V4.1-Flash
      api_base: http://nginx-dsv4p1-svc.ctcsoc-gpu-model-prod.svc.cluster.local./v1
    model_info:
      mode: chat
```

### 支援的值

| 值 | 意義 |
|---|---|
| `null` / 未設定 / `""` / `none` | 不壓縮（預設） |
| `gzip` | gzip，level 1 |
| `gzip:<level>` | gzip，level 0–9 |
| `zstd` | zstd，level 3 |
| `zstd:<level>` | zstd，level 1–22 |

解析規則：

- strip 空白、轉小寫
- `<level>` 接受十進位非負整數，寫法會正規化，例如 `" ZSTD:05 "` -> `"zstd:5"`
- 非法值（codec 錯誤、level 超出範圍、負數、非字串）丟 `ValidationError`

## 改動檔案

所有解析、型別與壓縮邏輯集中在單一新檔案，上游檔案只保留必要且明確的 hook。

### 新增

- `litellm/custom_payload_compression.py`
  - `parse_payload_compression()`
  - `normalize_payload_compression()`
  - `PayloadCompression = Annotated[str | None, BeforeValidator(normalize_payload_compression)]`
  - `compress_request_body()`
  - `compress_request_body_for_litellm_params()`
  - gzip / zstd 實作與 fallback

### 修改

- `litellm/types/router.py`
  - `Deployment`、`updateDeployment` 增加 `payload_compression: PayloadCompression = None`
  - `DeploymentTypedDict` 增加 `payload_compression`
- `litellm/proxy/_types.py`
  - `ModelParams` 增加 `payload_compression: PayloadCompression = None`
  - `ConfigYAML` 透過 `ModelParams` 取得欄位，Admin UI 的 `/config/update` 與 JSON schema 都會認識此欄位
- `litellm/router_rust/invoke/shaping.py`
  - `update_kwargs_with_deployment()` 讀取 deployment 的 `payload_compression`，正規化後放入該 request 的 metadata
  - 同時移除 client 可能傳入的同名 kwarg
- `litellm/llms/custom_httpx/llm_http_handler.py`
  - `BaseLLMHTTPHandler._make_common_async_call()` 與 `_make_common_sync_call()` 在送出前呼叫 `compress_request_body_for_litellm_params()`，改送壓縮後的 headers / body

## 設計

### 資料流

1. Router 載入 config 時，deployment 會經過 `Deployment(...)` Pydantic 驗證與正規化。
2. `update_kwargs_with_deployment()` 把正規化後的設定寫入 request metadata：
   - key 為 `_payload_compression`
   - metadata bucket 沿用既有規則（`metadata` 或 `litellm_metadata`）
   - deployment 未設定時會移除該 key，避免 retry / fallback 殘留
3. `BaseLLMHTTPHandler` 的 async / sync 共同呼叫點從 `litellm_params` 的 metadata 取出設定，序列化 JSON body 後壓縮，再把新的 headers / body 交給 `AsyncHTTPHandler.post()` / `HTTPHandler.post()`。
4. `AsyncHTTPHandler` 既有邏輯會把 bytes 放到 `content=`，`Content-Length` 由 httpx 依壓縮後長度重新計算。
5. retry 迴圈每輪都重新從目前的 `data` 產生 body，因此 retry 時 provider transform 產生的新 body 也會被壓縮。

### 為什麼使用 metadata 傳遞

若要把設定沿著 `shaping -> main -> get_litellm_params -> litellm_params -> http_handler` 顯式傳遞，需要額外修改 `main.py`、`get_litellm_params.py`、`types/utils.py`、`http_handler.py`。改用 litellm 既有的 request metadata 通道後，上游改動集中在 4 個檔案，同時保留 Pydantic 驗證與 schema 支援。

### 為什麼不使用 monkey patch

先前曾評估把所有 hook 用 runtime monkey patch 集中在單一檔案，但這種做法依賴私有函式名稱與 Pydantic 內部結構，且 import hook 與動態 Pydantic field 注入在上游重構後可能靜默失效。目前版本改用明確的 import 與呼叫點：日後 merge upstream 時衝突會直接顯示在 diff，型別檢查或測試也會直接抓到。

## 壓縮行為

只有以下條件全部成立才會壓縮：

- model 有設定合法的 `payload_compression`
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
- client 傳入的 `payload_compression` 會被 `shaping.py` 移除，不會洩漏到 provider request body
- metadata 中的 `_payload_compression` 不會進入 provider request body；但若 callback 或 tracing 會序列化完整 metadata，可能看到這個內部 key

## 驗證結果

驗證在 litellm container 內進行（Python 3.13.18，掛載本工作區 `/src`，`PYTHONPATH=/src`），使用本地 mock HTTP upstream 檢查收到的 header / body，並解壓縮比對原始 JSON。

### Pydantic / Config

- `Deployment`、`updateDeployment`、`ModelParams`、`ConfigYAML` 接受 `zstd`、`zstd:5`、`gzip`、`gzip:6`、`" ZSTD:05 "`（正規化為 `zstd:5`）、空字串/`none`/`null`（`None`）
- 上述 model class 都拒絕 `lz4`、`zstd:0`、`zstd:23`、`gzip:10`、`gzip:`、非字串，丟 `ValidationError`
- `ConfigYAML.model_json_schema()` 的 `ModelParams.properties` 包含 `payload_compression`
- `Router(model_list=[... payload_compression: lz4 ...])` 在建立 deployment 時直接拒絕

### Request 壓縮

| 設定 | 收到的 `Content-Encoding` | 結果 |
|---|---|---|
| `zstd` | `zstd` | 壓縮成功 |
| `zstd:10` | `zstd` | 壓縮成功 |
| `gzip` | `gzip` | 壓縮成功 |
| `gzip:6` | `gzip` | 壓縮成功 |
| 未設定 / 空字串 | 無 | 原樣送出 |
| 小 body | 無 | 原樣送出（< 1 KiB） |

其他驗證項目：

- 解壓縮後的 JSON 與原始 request 一致
- provider request body 沒有 `payload_compression` 或 metadata 欄位洩漏
- streaming（SSE）request 的 request body 正確壓縮，streaming response 正常
- sync `router.completion()`、async `router.acompletion()` 都正常
- 壓縮請求之後再送未設定的 model，不會沿用前一個請求的設定
- 90 個併發請求（30 個 `zstd`、30 個 `gzip`、30 個未設定）header 全部與各自 model 一致

### Level 實際生效

同一份約 32.5 KB 的 JSON：

| 設定 | 壓縮後大小 |
|---|---:|
| `zstd`（level 3） | 14,303 bytes |
| `zstd:1` | 15,088 bytes |
| `zstd:19` | 14,024 bytes |
| `gzip`（level 1） | 15,886 bytes |
| `gzip:6` | 15,299 bytes |

## 限制與待辦

- 目前僅涵蓋走 `BaseLLMHTTPHandler._make_common_async_call()` / `_make_common_sync_call()` 的 provider 路徑；目標的 `hosted_vllm` 使用此路徑
- 接收端必須支援對應的 `Content-Encoding`（gzip / zstd）；後端 nginx sidecar `tiny-gateway` 已支援兩種格式
- 尚未將容器內的 smoke test 轉成 repo 內的 pytest；建議 merge 前補上 parser / validation、壓縮條件、header 與 body 結果的 unit tests
- 設定主要針對 YAML `model_list`；動態 DB 模型管理是否持久化頂層 `payload_compression` 需視既有 DB schema 而定，本改動未新增 migration
- image 內需安裝 `backports.zstd` 才能使用 zstd；未安裝時會 fallback 成 gzip level 1
