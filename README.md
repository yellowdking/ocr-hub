# ocr-hub

轻量级独立中英文 OCR 服务，供桌面端、浏览器插件与自动化工作流通过统一 HTTP 接口或 OpenAI Vision 协议调用，共享单份模型与自适应预处理流水线。

## 快速启动

### Docker Compose

```bash
docker compose up -d
# 查看自动生成的访问密钥
docker exec ocr-hub ocr-hub key
```

### Docker

```bash
docker run -d \
  --name ocr-hub \
  -p 127.0.0.1:18620:18620 \
  -v ocr-models:/opt/ocr-hub/models \
  --restart unless-stopped \
  bbplin/ocr-hub:latest

# 获取自动生成的访问密钥（或启动时传入 -e OCR_API_KEY=your-secret-key）
docker exec ocr-hub ocr-hub key
```

默认仅监听宿主机回环地址 `127.0.0.1:18620`，强制启用密钥认证并关闭 Web 界面与接口文档；本地调试可显式设置 `-e OCR_WEB_UI=true` 后访问 `http://127.0.0.1:18620/`。

### 本地命令行（uv）

```bash
uv sync
uv run ocr-hub preload --model fast
uv run ocr-hub serve --host 127.0.0.1 --port 18620

# 查看当前生效密钥
uv run ocr-hub key

# 单次识别文件（自动读取本机密钥调用已运行服务，未运行时自动本地执行）
uv run ocr-hub run ./sample.png

# 使用请求签名调用服务端
uv run ocr-hub run ./sample.png --sign
```

## 鉴权模式与安全部署

所有 `/v1/*` 业务接口支持两种鉴权级别（由环境变量 `OCR_REQUIRE_SIGNATURE` 控制）：

1. **标准密钥模式（`OCR_REQUIRE_SIGNATURE=false`，默认）**
   - 适合本机回环（`127.0.0.1`）、局域网或已挂载 HTTPS 的反向代理环境。
   - 客户端可通过 `Authorization: Bearer <key>`、`X-API-Key: <key>` **或** HMAC 签名请求头调用，可直接接入 Pot、Bob、Cherry Studio、NextChat、ShareX、Dify、n8n 等通用工具。
2. **强制请求签名模式（`OCR_REQUIRE_SIGNATURE=true`，公网直连推荐）**
   - 拒绝一切明文 `Bearer` / `X-API-Key` 请求，强制所有 `/v1/*` 接口校验 `X-OCR-Timestamp`、`X-OCR-Nonce`、`X-OCR-Signature`（含时间戳窗口与防重放缓存），密钥永不在网络中明文传输。
   - `/health` 与 `/healthz` 存活探针始终免密返回 `{"status":"ok"}`，确保容器与监控健康检查正常运行。

### HMAC-SHA256 签名规范

```text
payload = "{timestamp}\n{nonce}\n{HTTP_METHOD}\n{path_with_query}\n{sha256_hex(raw_body)}"
signature = hmac_sha256_hex(api_key, payload)
```

请求头：
- `X-OCR-Timestamp`: 当前 Unix 秒级时间戳（默认允许 `±300s` 偏差）
- `X-OCR-Nonce`: `8~128` 位随机字符串（防重放）
- `X-OCR-Signature`: 小写十六进制签名值

## 生态工具与多格式兼容接入

### 1. `/v1/ocr` 多格式输入兼容

`POST /v1/ocr` 同时支持以下 4 种请求体，无需修改客户端习惯：

- **原始二进制流**：`Content-Type: image/png`、`image/jpeg`、`image/webp`、`image/bmp`、`image/gif`、`application/pdf`、`application/octet-stream`
- **表单文件上传（`multipart/form-data`）**：自动识别 `file`、`image`、`img`、`upload`、`document` 字段（兼容 ShareX、GoldenDict、curl `-F`、浏览器表单）
- **JSON 请求体（`application/json`）**：自动识别 `image`、`image_base64`、`file`、`data` 字段（支持纯 Base64 或 `data:image/...;base64,...`），可选 `"format": "text" | "json" | "markdown"`
- **URL 编码表单（`application/x-www-form-urlencoded`）**：支持 `image=<base64>&format=text`（兼容 AutoHotkey、快捷指令等脚本工具）

### 2. OpenAI Vision 兼容接口（Pot / Bob / Cherry Studio / NextChat / Dify / n8n）

`ocr-hub` 原生提供 `GET /v1/models` 与 `POST /v1/chat/completions`（支持普通响应与 `stream: true` SSE 流式输出）：

- **API 地址（Base URL）**：`http://127.0.0.1:18620/v1`
- **API Key**：`ocr-hub key` 输出的密钥（需服务端 `OCR_REQUIRE_SIGNATURE=false`；若公网部署建议前置 HTTPS 反代或使用原生支持 HMAC 签名的客户端如 **润记 RunNote**）
- **模型名称**：`fast`（默认快速模型）或 `accurate`（高精度模型；亦兼容传入任意自定义模型名自动映射）

```bash
curl http://127.0.0.1:18620/v1/chat/completions \
  -H "Authorization: Bearer ${OCR_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fast",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}
      ]
    }]
  }'
```

### 3. ShareX 自定义上传器示例

```json
{
  "Version": "16.1.0",
  "Name": "ocr-hub",
  "DestinationType": "ImageUploader",
  "RequestMethod": "POST",
  "RequestURL": "http://127.0.0.1:18620/v1/ocr?format=text",
  "Headers": {
    "X-API-Key": "your-secret-key"
  },
  "Body": "MultipartFormData",
  "FileFormName": "image",
  "URL": "{response}"
}
```

### 4. Python 零依赖标准库签名调用示例（开启 `OCR_REQUIRE_SIGNATURE=true`）

```python
import hashlib, hmac, secrets, time, urllib.request

secret = "your-secret-key"
path = "/v1/ocr?format=text"
body = open("sample.png", "rb").read()
ts = str(int(time.time()))
nonce = secrets.token_hex(12)
payload = f"{ts}\n{nonce}\nPOST\n{path}\n{hashlib.sha256(body).hexdigest()}"
sig = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()

req = urllib.request.Request(
    f"http://127.0.0.1:18620{path}",
    data=body,
    headers={
        "Content-Type": "image/png",
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nonce,
        "X-OCR-Signature": sig,
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as resp:
    print(resp.read().decode("utf-8"))
```

### 5. curl / Node.js 快速调用

```bash
export OCR_KEY="your-secret-key"

# 表单上传（file 或 image 字段均可）
curl -H "X-API-Key: ${OCR_KEY}" -F "image=@sample.png" "http://127.0.0.1:18620/v1/ocr?format=text"

# 二进制直传 + 区域裁剪 (x,y,w,h)
curl -H "X-API-Key: ${OCR_KEY}" -H "Content-Type: image/png" \
  --data-binary "@sample.png" "http://127.0.0.1:18620/v1/ocr?roi=0,0,800,400&format=markdown"
```

## HTTP API 概览

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health`, `/healthz` | 容器与监控存活探针（免密返回 `{"status":"ok"}`） |
| `GET` | `/v1/health` | 详细运行状态（本机回环免密，外部访问需鉴权） |
| `GET` | `/v1/models` | OpenAI 兼容模型列表（`fast` / `accurate` 及加载状态） |
| `POST` | `/v1/ocr` | 单文件识别（二进制流 / `multipart` / `JSON` / `urlencoded`，支持图片与 PDF） |
| `POST` | `/v1/ocr/batch` | 批量识别（最多 16 项，单条失败隔离） |
| `POST` | `/v1/chat/completions` | OpenAI Vision 兼容识图接口（支持 JSON 与 SSE 流式响应） |
| `GET` | `/` | Web 调试界面（默认关闭，需 `OCR_WEB_UI=true`） |

### `/v1/ocr` 可选参数

- `model`：`fast`（默认）或 `accurate`
- `roi`：裁剪区域 `x,y,w,h`（返回坐标自动映射回原图）
- `sort`：`true`（默认，按阅读顺序排列）或 `false`
- `preprocess`：`true`（默认，EXIF 方向校正、透明底合成白底、深色画板浅色笔迹自动反相、尺寸适配与留白）或 `false`
- `min_score`：置信度阈值，默认 `0.5`（`0.0` ~ `1.0`）
- `format`：`json`（默认）、`text`（纯文本）或 `markdown`（多页自动分隔）

## 环境变量配置

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OCR_HOST` | `127.0.0.1` | 监听地址（Docker 镜像内为 `0.0.0.0`） |
| `OCR_PORT` | `18620` | 监听端口 |
| `OCR_API_KEY` | `""` | 访问密钥（留空且未开启匿名时自动生成并持久化 `.api_key`） |
| `OCR_ALLOW_ANONYMOUS` | `false` | 是否允许无密钥匿名访问 |
| `OCR_REQUIRE_SIGNATURE` | `false` | 是否强制要求 HMAC 时间戳与请求体签名认证 |
| `OCR_SIGNATURE_TTL_SECONDS` | `300` | 签名时间戳允许的最大偏差秒数 |
| `OCR_ALLOWED_IPS` | `""` | 允许访问的 IP 或网段（逗号分隔，回环地址始终放行） |
| `OCR_CORS_ORIGINS` | `"*"` | 允许跨域访问的 Origin（逗号分隔，设为空字符串禁用 CORS） |
| `OCR_WEB_UI` | `false` | 是否启用 `/` Web 界面 |
| `OCR_ENABLE_DOCS` | `false` | 是否启用 `/docs`、`/redoc`、`/openapi.json` |
| `OCR_AUTH_MAX_FAILURES` | `10` | 单 IP 鉴权失败上限（触发临时封禁） |
| `OCR_AUTH_BAN_SECONDS` | `600` | 鉴权失败超限后的封禁秒数 |
| `OCR_SSL_CERTFILE` | `""` | TLS 证书文件路径 |
| `OCR_SSL_KEYFILE` | `""` | TLS 私钥文件路径 |
| `OCR_DEFAULT_MODEL` | `fast` | 默认模型档位（`fast` / `accurate`） |
| `OCR_PRELOAD_DEFAULT` | `false` | 启动时是否立即加载默认模型到内存 |
| `OCR_IDLE_UNLOAD_SECONDS` | `300` | 空闲自动释放内存秒数（`<=0` 禁用） |
| `OCR_MAX_CONCURRENCY` | `2` | 最大并发推理数 |
| `OCR_MAX_QUEUE` | `16` | 最大排队请求数（超出返回 HTTP `429`） |
| `OCR_MAX_UPLOAD_MB` | `15` | 单文件最大体积（MB，超出返回 HTTP `413`） |
| `OCR_MAX_IMAGE_SIDE` | `4096` | 预处理最大边长限制（像素） |
| `OCR_MAX_PDF_PAGES` | `20` | PDF 单次最多识别页数 |
| `OCR_INTRA_THREADS` | `0` | 单会话 CPU 线程数（`0` 为自动） |
| `OCR_MODEL_DIR` | `""` | 模型与自动生成密钥存储目录（Docker 镜像内为 `/opt/ocr-hub/models`） |

## 许可证

Apache-2.0
