# ocr-hub

轻量级独立中英文 OCR 服务。**内置免密钥防滥用协议（`OHP-v1`）**：服务端在 VPS 一键部署无需管理任何密钥，集成 `ocr-hub` 协议的客户端程序**只需填写 `IP` 与 `端口`**即可自动完成握手与签名认证，彻底拦截公网扫描器、裸 `curl` 爬虫、抓包重放与恶意并发滥用。

## 快速部署（VPS / 本地零配置启动）

### Docker Compose

```bash
docker compose up -d
```

### Docker 一键启动

```bash
docker run -d \
  --name ocr-hub \
  -p 18620:18620 \
  -v ocr-models:/opt/ocr-hub/models \
  --restart unless-stopped \
  bbplin/ocr-hub:latest
```

启动即自带完整防护，**无需生成、查看或手动配置任何密钥**。健康探针：`http://<IP>:18620/health`。

---

## 程序接入（只需填 IP 和端口）

### 1. Python 内置零依赖客户端 SDK（`OcrClient`）

任何使用 `ocr-hub` 的 Python 程序只需传入服务器 `IP` 与 `端口`（默认 `18620`），客户端在底层自动完成 `OHP-v1` 协议握手、系统时钟偏差自动校准、10 分钟无状态票据缓存与请求体防重放签名：

```python
from ocr_hub import OcrClient

ocr = OcrClient("127.0.0.1", 18620)  # 替换为你的 VPS IP 与端口

# 识别本地图片或 PDF（直接返回纯文本）
text = ocr.recognize_file("sample.png")
print(text)

# 识别内存图片字节并获取带坐标的完整 JSON
result = ocr.recognize_bytes(open("sample.png", "rb").read(), fmt="json")
print(result["text"], result["meta"])

# 表格与版面识别（输出 Markdown）
md = ocr.recognize_bytes(open("table.png", "rb").read(), fmt="markdown")
print(md)
```

### 2. 命令行直接调用（`ocr-hub run`）

```bash
# 只填远程 IP 和端口即可识别
ocr-hub run ./sample.png --host 127.0.0.1 --port 18620

# 输出完整坐标 JSON 或 Markdown 表格
ocr-hub run ./sample.png --host 127.0.0.1 --port 18620 --json
ocr-hub run ./table.png --host 127.0.0.1 --port 18620 --format markdown
```

## 识别增强特性（`v0.5.0`）

- **自动方向矫正**：自动检测 `0° / 90° / 180° / 270°` 旋转页面并还原坐标与阅读顺序。
- **超长截图切片**：超长竖图/横图自动滑窗切片识别并去重拼接，避免压缩失真。
- **混合 PDF 解析**：数字 PDF 直提原生文字层，扫描页自动回退至 `300 DPI` 高清识别。
- **表格与版面 Markdown**：`POST /v1/ocr?format=markdown` 自动识别表格结构并输出 Markdown 管道表格。
- **预置全量模型**：Docker 镜像构建阶段已预载 `fast`、`accurate` 及方向/版面/表格模型权重。

### 3. 第三方闭源软件桥接（ShareX / Pot / Bob / Cherry Studio）

若需要在本机让不支持 `OHP-v1` 协议的第三方工具安全调用远端 VPS，可在本地一键启动回环桥接代理：

```bash
ocr-hub proxy --remote <VPS_IP>:18620 --listen 127.0.0.1:18621
```

随后在 ShareX、Pot、Bob、Cherry Studio 等软件中将接口填为本机 `http://127.0.0.1:18621/v1/ocr`（或 OpenAI Vision 地址 `http://127.0.0.1:18621/v1`），代理由本机自动封装 `OHP-v1` 协议转发至 VPS。

---

## 内置防滥用安全机制（`OHP-v1`）

默认启用 `OCR_AUTH_MODE=builtin`，无需人工干预即可提供多层防滥用保护：

1. **两阶段无状态协议握手（`/v1/handshake` → 绑定 IP 的短期票据 + 请求体签名）**
   - 未经握手的扫描器、裸 `curl`、通用 OpenAI 盗刷爬虫、跨站表单请求一律在入口层返回 `401`，零模型唤醒开销。
   - 握手内置 `409` 自动时钟同步，即使客户端设备时间偏差数十分钟也能无感自愈。
   - 每个业务请求均对 `timestamp + nonce + method + path + sha256(raw_body)` 进行会话签名并经 `ReplayCache` 拦截重放包。
2. **单 IP 速率配额与并发隔离**
   - 默认限制单 IP 每分钟 `30` 次识别请求（突发 `10` 次）及最多 `2` 个并发推理槽位，防止恶意脚本占满小内存 VPS 队列。
   - 连续非法扫描自动触发单 IP 临时封禁（默认 8~10 次失败封禁 10~15 分钟）。
3. **文件魔数前置快筛**
   - 解码前先在微秒级校验 `PNG / JPEG / WEBP / GIF / BMP / TIFF / PDF` 文件头，垃圾二进制流直接丢弃。
4. **可选私有密钥覆盖（按需开启）**
   - 若企业私有环境需要额外固定密钥隔离，仅需设置环境变量 `OCR_API_KEY=your-key`（或 `OCR_AUTH_MODE=key`）即可无缝切换为私有密钥模式。

---

## HTTP API 概览

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health`, `/healthz` | 容器与监控存活探针（免认证返回 `{"status":"ok"}`） |
| `POST` | `/v1/handshake` | `OHP-v1` 协议自动握手与时钟校准接口 |
| `GET` | `/v1/health` | 详细运行状态（本机回环免认证，外部访问需协议认证） |
| `GET` | `/v1/models` | OpenAI 兼容模型列表（`fast` / `accurate` 及加载状态） |
| `POST` | `/v1/ocr` | 单文件识别（二进制流 / `multipart` / `JSON` / `urlencoded`，支持图片与 PDF） |
| `POST` | `/v1/ocr/batch` | 批量识别（最多 16 项，单条失败隔离） |
| `POST` | `/v1/chat/completions` | OpenAI Vision 兼容识图接口（支持 JSON 与 SSE 流式响应） |
| `GET` | `/` | Web 调试界面（默认关闭，需 `OCR_WEB_UI=true`） |

## 环境变量配置

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OCR_HOST` | `127.0.0.1` | 监听地址（Docker 镜像内为 `0.0.0.0`） |
| `OCR_PORT` | `18620` | 监听端口 |
| `OCR_AUTH_MODE` | `builtin` | 鉴权模式：`builtin`（默认内置免密防滥用）、`key`（私有密钥）、`none`（无鉴权） |
| `OCR_API_KEY` | `""` | 可选私有密钥（非空时自动切换至 `key` 模式） |
| `OCR_TICKET_TTL_SECONDS` | `600` | `OHP-v1` 协议握手票据有效期（秒） |
| `OCR_SIGNATURE_TTL_SECONDS` | `300` | 请求时间戳允许的最大偏差秒数 |
| `OCR_RATE_LIMIT_RPM` | `30` | 单 IP 每分钟最大识别请求数（`<=0` 不限制） |
| `OCR_RATE_LIMIT_BURST` | `10` | 单 IP 突发令牌容量 |
| `OCR_HANDSHAKE_RPM` | `20` | 单 IP 每分钟最大握手次数 |
| `OCR_MAX_PER_IP_INFLIGHT` | `2` | 单 IP 最大并发推理请求数 |
| `OCR_AUTH_MAX_FAILURES` | `10` | 单 IP 鉴权失败上限（触发临时封禁） |
| `OCR_AUTH_BAN_SECONDS` | `600` | 鉴权失败超限后的封禁秒数 |
| `OCR_ALLOWED_IPS` | `""` | 允许访问的 IP 或网段（逗号分隔，回环地址始终放行） |
| `OCR_CORS_ORIGINS` | `"*"` | 允许跨域访问的 Origin |
| `OCR_WEB_UI` | `false` | 是否启用 `/` Web 界面 |
| `OCR_ENABLE_DOCS` | `false` | 是否启用 `/docs`、`/redoc`、`/openapi.json` |
| `OCR_DEFAULT_MODEL` | `fast` | 默认模型档位（`fast` / `accurate`） |
| `OCR_PRELOAD_DEFAULT` | `false` | 启动时是否立即加载默认模型到内存 |
| `OCR_IDLE_UNLOAD_SECONDS` | `300` | 空闲自动释放内存秒数（`<=0` 禁用） |
| `OCR_MAX_CONCURRENCY` | `2` | 全局最大并发推理数 |
| `OCR_MAX_QUEUE` | `16` | 最大排队请求数（超出返回 HTTP `429`） |
| `OCR_MAX_UPLOAD_MB` | `15` | 单文件最大体积（MB，超出返回 HTTP `413`） |
| `OCR_MAX_IMAGE_SIDE` | `3840` | 输入图像最长边上限（像素） |
| `OCR_AUTO_ORIENT` | `true` | 是否自动矫正 `90° / 180° / 270°` 页面方向 |
| `OCR_ENABLE_SLICE` | `true` | 是否对超长截图启用滑窗切片识别 |
| `OCR_PDF_NATIVE_TEXT` | `true` | 是否优先提取数字 PDF 原生文字层 |
| `OCR_PDF_DPI` | `300` | PDF 扫描页栅格化 DPI |
| `OCR_BUILTIN_MODEL_DIR` | `""` | 镜像预置模型目录（挂载外部卷时作为只读兜底） |

## 许可证

Apache-2.0
