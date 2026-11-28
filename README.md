# ocr-hub

轻量级独立中英文 OCR 服务，供多个本地或内网应用通过统一 HTTP 接口调用，共享单份模型与预处理流水线。

## 快速启动

### Docker Compose

```bash
docker compose up -d
```

### Docker

```bash
docker run -d \
  --name ocr-hub \
  -p 18620:18620 \
  --restart unless-stopped \
  ghcr.io/yellowdking/ocr-hub:latest
```

镜像已内置默认中英文快速模型（`fast`），启动后可直接访问：

- Web 界面：`http://127.0.0.1:18620/`
- 健康检查：`http://127.0.0.1:18620/v1/health`

### 本地命令行（uv）

```bash
uv sync
uv run ocr-hub preload --model fast
uv run ocr-hub serve --host 0.0.0.0 --port 18620

# 单次识别文件（优先调用已运行服务，未运行时自动本地执行）
uv run ocr-hub run ./sample.png
```

## 多语言接入示例

### curl

```bash
# 上传图片或 PDF，返回结构化 JSON
curl -F "file=@sample.png" http://127.0.0.1:18620/v1/ocr

# 仅返回纯文本（适合脚本或命令行管道）
curl -F "file=@sample.png" "http://127.0.0.1:18620/v1/ocr?format=text"

# 直接发送二进制流 + 指定区域裁剪 (x,y,w,h)
curl --data-binary "@sample.png" \
  -H "Content-Type: image/png" \
  "http://127.0.0.1:18620/v1/ocr?roi=0,0,800,400&format=text"
```

### Python（httpx / requests）

```python
import httpx

with open("sample.png", "rb") as f:
    resp = httpx.post(
        "http://127.0.0.1:18620/v1/ocr",
        files={"file": ("sample.png", f, "image/png")},
        data={"model": "fast"},
        timeout=30.0,
    )
resp.raise_for_status()
data = resp.json()
print(data["text"])
```

### Node.js / JavaScript（fetch）

```javascript
import { readFile } from "node:fs/promises";

const bytes = await readFile("sample.png");
const form = new FormData();
form.append("file", new Blob([bytes], { type: "image/png" }), "sample.png");

const res = await fetch("http://127.0.0.1:18620/v1/ocr", {
  method: "POST",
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
| `GET` | `/` | Web 测试界面（支持拖拽、粘贴截图、复制结果） |
| `GET` | `/v1/health` | 服务健康状态、已加载模型与队列深度 |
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

配置 `OCR_API_KEY` 后，访问 `/v1/ocr`、`/v1/ocr/batch`、`/v1/models` 时需携带请求头 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。

## 环境变量配置

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OCR_HOST` | `0.0.0.0` | 监听地址 |
| `OCR_PORT` | `18620` | 监听端口 |
| `OCR_API_KEY` | `""` | 访问密钥（留空则不校验） |
| `OCR_DEFAULT_MODEL` | `fast` | 默认模型档位（`fast` / `accurate`） |
| `OCR_PRELOAD_DEFAULT` | `false` | 启动时是否立即加载默认模型到内存 |
| `OCR_IDLE_UNLOAD_SECONDS` | `300` | 空闲自动释放内存秒数（`<=0` 禁用） |
| `OCR_MAX_CONCURRENCY` | `2` | 最大并发推理数 |
| `OCR_MAX_QUEUE` | `16` | 最大排队请求数（超出返回 HTTP `429`） |
| `OCR_MAX_UPLOAD_MB` | `15` | 单文件最大体积（MB，超出返回 HTTP `413`） |
| `OCR_MAX_IMAGE_SIDE` | `4096` | 预处理最大边长限制（像素） |
| `OCR_MAX_PDF_PAGES` | `20` | PDF 单次最多识别页数 |
| `OCR_INTRA_THREADS` | `0` | 单会话 CPU 线程数（`0` 为自动） |
| `OCR_MODEL_DIR` | `""` | 模型缓存目录（Docker 镜像内默认为 `/opt/ocr-hub/models`） |

## 许可证

Apache-2.0
