# Realtek Custom Request Payload Compression

這份文件說明本 fork 新增的 per-model request body 壓縮功能。設定的 key 是 `rtk_payload_compression`，放在 deployment 的 `litellm_params` 內，用來標示這是 RTK fork 的專有功能。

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
    model_info:
      mode: chat
```

舊的頂層設定位置與舊名稱 `payload_compression` 已不再讀取，必須移到 `litellm_params.rtk_payload_compression`。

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

## 改動檔案

所有解析、型別與壓縮邏輯集中在單一新檔案，上游檔案只保留必要且明確的 hook。

### 新增

- `litellm/rtk_payload_compression.py`
  - `parse_rtk_payload_compression()`
  - `normalize_rtk_payload_compression()`
  - `RtkPayloadCompression = Annotated[str | None, BeforeValidator(normalize_rtk_payload_compression)]`
  - `compress_request_body()`
  - `compress_request_body_for_litellm_params()`
  - gzip / zstd 實作與 fallback

### 修改

- `litellm/types/router.py`
  - `GenericLiteLLMParams` 增加 `rtk_payload_compression: RtkPayloadCompression = None`，因此 `LiteLLM_Params` 與 `updateLiteLLMParams` 都會驗證並正規化 `litellm_params.rtk_payload_compression`
  - `LiteLLMParamsTypedDict` 增加 `rtk_payload_compression`
  - `Deployment`、`updateDeployment`、`DeploymentTypedDict` 不再接受頂層 `payload_compression`
- `litellm/types/litellm_params.py`
  - `ProviderConnection` 增加 `rtk_payload_compression`，讓這個 key 被視為 LiteLLM 專用參數，不會被送進 provider request body
- `litellm/proxy/_types.py`
  - `ModelParams` 的 `litellm_params` validator 會正規化並驗證巢狀的 `rtk_payload_compression`
  - `ConfigYAML` 透過 `ModelParams` 取得相同驗證；`/config/update` 與 JSON schema 都會認識此欄位
- `litellm/router_rust/invoke/shaping.py`
  - `update_kwargs_with_deployment()` 從 deployment 的 `litellm_params` 讀取 `rtk_payload_compression`，正規化後放入該 request 的 metadata
  - 同時移除 client 可能傳入的同名 kwarg，避免覆蓋 deployment 設定
- `litellm/llms/custom_httpx/llm_http_handler.py`
  - `BaseLLMHTTPHandler._make_common_async_call()` 與 `_make_common_sync_call()` 在送出前呼叫 `compress_request_body_for_litellm_params()`，改送壓縮後的 headers / body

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
- client 傳入的 `rtk_payload_compression` 會被 `shaping.py` 移除，不會洩漏到 provider request body
- metadata 中的 `_rtk_payload_compression` 不會進入 provider request body；但若 callback 或 tracing 會序列化完整 metadata，可能看到這個內部 key

## 驗證項目

- `Deployment`、`updateDeployment`（巢狀 `litellm_params`）、`ModelParams`、`ConfigYAML` 接受 `zstd`、`zstd:5`、`gzip`、`gzip:6`、`" ZSTD:05 "`（正規化為 `zstd:5`）、空字串 / `none` / `null`（`None`）
- 上述 model class 都拒絕 `lz4`、`zstd:0`、`zstd:23`、`gzip:10`、`gzip:`、非字串，丟 `ValidationError`
- 頂層的 `rtk_payload_compression` 或舊名稱 `payload_compression` 不會觸發壓縮
- `rtk_payload_compression` 不會被當成 provider optional param 送出
- 解壓縮後的 JSON 與原始 request 一致
- provider request body 沒有 `rtk_payload_compression` 或 metadata 欄位洩漏
- streaming（SSE）request 的 request body 正確壓縮，streaming response 正常
- sync `router.completion()`、async `router.acompletion()` 都正常
- 壓縮請求之後再送未設定的 model，不會沿用前一個請求的設定

## 限制與待辦

- 目前僅涵蓋走 `BaseLLMHTTPHandler._make_common_async_call()` / `_make_common_sync_call()` 的 provider 路徑；目標的 `hosted_vllm` 使用此路徑
- 接收端必須支援對應的 `Content-Encoding`（gzip / zstd）；後端 nginx sidecar `tiny-gateway` 已支援兩種格式
- 設定存在 `litellm_params` JSON 內，動態 DB 模型管理可隨既有的 `litellm_params` 欄位保存，未新增 migration
- image 內需安裝 `backports.zstd` 才能使用 zstd；未安裝時會 fallback 成 gzip level 1
