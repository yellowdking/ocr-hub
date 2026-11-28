# ocr-hub

轻量级独立中英文 OCR 服务，供多个本地或内网应用通过统一 HTTP 接口调用，共享单份模型与预处理流水线。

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

默认仅监听宿主机回环地址 `127.0.0.1:18620`，并强制启用密钥认证与关闭 Web 界面及接口文档；如需本地浏览器调试，可显式设置 `-e OCR_WEB_UI=true` 后访问 `http://127.0.0.1:18620/`。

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

## 安全与服务器部署建议

1. **默认绑定回环地址**：云服务器部署时保持 `127.0.0.1:18620:18620`，同机容器通过 Docker 内部网络或宿主机回环访问，避免将 `18620` 直接暴露到公网。
2. **跨机调用走反向代理或防火墙白名单**：如需外部应用远程调用，请通过 Nginx / Caddy 挂载 HTTPS 反向代理，或配置云安全组 / 防火墙与 `OCR_ALLOWED_IPS`（如 `10.0.0.0/8,203.0.113.10`）。
3. **防重放请求签名**：公网或不可信网络调用可开启 `OCR_REQUIRE_SIGNATURE=true`，强制校验时间戳、随机串与请求体签名，避免明文传递密钥。

## 多语言接入示例

所有业务接口均支持 `X-API-Key: <key>` 或 `Authorization: Bearer <key>`。

### curl

```bash
export OCR_KEY="your-secret-key"

# 上传图片或 PDF，返回结构化 JSON
curl -H "X-API-Key: ${OCR_KEY}" \
  -F "file=@sample.png" \
  http://127.0.0.1:18620/v1/ocr

# 仅返回纯文本
curl -H "Authorization: Bearer ${OCR_KEY}" \
  -F "file=@sample.png" \
  "http://127.0.0.1:18620/v1/ocr?format=text"

# 直接发送二进制流 + 指定区域裁剪 (x,y,w,h)
curl -H "X-API-Key: ${OCR_KEY}" \
  -H "Content-Type: image/png" \
  --data-binary "@sample.png" \
  "http://127.0.0.1:18620/v1/ocr?roi=0,0,800,400&format=text"
```

### Python（httpx / requests）

```python
import httpx

with open("sample.png", "rb") as f:
    resp = httpx.post(
        "http://127.0.0.1:18620/v1/ocr",
        headers={"X-API-Key": "your-secret-key"},
        files={"file": ("sample.png", f, "image/png")},
        data={"model": "fast"},
        timeout=30.0,
    )
resp.raise_for_status()
print(resp.json()["text"])
```

### Python 请求签名示例（开启 `OCR_REQUIRE_SIGNATURE=true` 时）

```python
import hashlib, hmac, secrets, time, httpx

secret = "your-secret-key"
path = "/v1/ocr?format=text"
body = open("sample.png", "rb").read()
ts = str(int(time.time()))
nonce = secrets.token_hex(16)
body_sha256 = hashlib.sha256(body).hexdigest()
canonical = f"{ts}\n{nonce}\nPOST\n{path}\n{body_sha256}".encode()
sig = hmac.new(secret.encode(), canonical, hashlib.sha256).hexdigest()

resp = httpx.post(
    f"http://127.0.0.1:18620{path}",
    content=body,
    headers={
        "Content-Type": "image/png",
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nonce,
        "X-OCR-Signature": sig,
    },
    timeout=30.0,
)
resp.raise_for_status()
print(resp.text)
```

### Node.js / JavaScript（fetch）

```javascript
import { readFile } from "node:fs/promises";

const bytes = await readFile("sample.png");
const form = new FormData();
form.append("file", new Blob([bytes], { type: "image/png" }), "sample.png");

const res = await fetch("http://127.0.0.1:18620/v1/ocr", {
  method: "POST",
  headers: { Authorization: "Bearer your-secret-key" },
  body: form,
});
const data = await res.json();
console.log(data.text);
```

### Go

```go
package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
)

func main() {
	f, err := os.Open("sample.png")
	if err != nil {
		panic(err)
	}
	defer f.Close()

	req, _ := http.NewRequest("POST", "http://127.0.0.1:18620/v1/ocr?format=text", f)
	req.Header.Set("Content-Type", "image/png")
	req.Header.Set("X-API-Key", "your-secret-key")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		panic(err)
	}
	defer resp.Body.Close()

	text, _ := io.ReadAll(resp.Body)
	fmt.Println(string(text))
}
```

### C#

```csharp
using System.Net.Http;
using System.Net.Http.Headers;

using var client = new HttpClient();
client.DefaultRequestHeaders.Add("X-API-Key", "your-secret-key");
await using var stream = File.OpenRead("sample.png");
using var content = new StreamContent(stream);
content.Headers.ContentType = new MediaTypeHeaderValue("image/png");

var resp = await client.PostAsync("http://127.0.0.1:18620/v1/ocr?format=text", content);
resp.EnsureSuccessStatusCode();
Console.WriteLine(await resp.Content.ReadAsStringAsync());
```

## HTTP API 概览

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/` | Web 测试界面（默认关闭，需 `OCR_WEB_UI=true`） |
| `GET` | `/v1/health` | 服务健康状态（本机回环免密，外部访问需鉴权） |
| `GET` | `/v1/models` | 可用模型档位（`fast` / `accurate`）及加载状态 |
| `POST` | `/v1/ocr` | 单文件识别（支持 `multipart/form-data`、`application/json` Base64、原始图片/PDF 二进制流） |
| `POST` | `/v1/ocr/batch` | 批量识别（最多 16 项，单条失败不影响其余结果） |

### `/v1/ocr` 可选参数

- `model`：`fast`（默认）或 `accurate`
- `roi`：裁剪区域 `x,y,w,h`（返回坐标自动映射回原图）
- `sort`：`true`（默认，按阅读顺序排列）或 `false`
- `preprocess`：`true`（默认，透明底合成白底、尺寸适配与留白）或 `false`
- `min_score`：置信度阈值，默认 `0.5`（`0.0` ~ `1.0`）
- `format`：设为 `text`（或请求头 `Accept: text/plain`）时直接返回纯文本

### JSON 响应示例

```json
{
  "text": "中文测试 OCR Hub 2026\n第二行文本",
  "lines": [
    {
      "text": "中文测试 OCR Hub 2026",
      "score": 0.992,
      "box": [[24.0, 18.0], [312.0, 18.0], [312.0, 52.0], [24.0, 52.0]],
      "rect": [24, 18, 288, 34],
      "page": 1
    }
  ],
  "meta": {
    "model": "fast",
    "width": 800,
    "height": 600,
    "pages": 1,
    "elapsed_ms": 84.3
  }
}
```

## 环境变量配置

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OCR_HOST` | `127.0.0.1` | 监听地址（Docker 镜像内为 `0.0.0.0`，建议宿主机映射 `127.0.0.1:18620:18620`） |
| `OCR_PORT` | `18620` | 监听端口 |
| `OCR_API_KEY` | `""` | 访问密钥（留空且未开启匿名时自动生成并持久化 `.api_key`） |
| `OCR_ALLOW_ANONYMOUS` | `false` | 是否允许无密钥匿名访问 |
| `OCR_REQUIRE_SIGNATURE` | `false` | 是否强制要求时间戳与请求体签名认证 |
| `OCR_SIGNATURE_TTL_SECONDS` | `300` | 签名时间戳允许的最大偏差秒数 |
| `OCR_ALLOWED_IPS` | `""` | 允许访问的 IP 或网段（逗号分隔，留空不限制，回环地址始终放行） |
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
