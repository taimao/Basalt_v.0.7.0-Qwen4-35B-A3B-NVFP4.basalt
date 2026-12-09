# Basalt 0.7.2 + Qwen4-35B-A3B NVFP4 部署实录

> 单卡 16 GB 显存跑 **Qwen4-35B-A3B**（35B 总参 / 3B 激活）的 Basalt 部署说明与实测数据。
> 测试环境：RTX 5070 Ti 16 GB / i9-10850K / 128 GB DDR4-3200 / Windows 11 / Basalt 0.7.2。

> **2026-12-09 更新**：升级到 Basalt 0.7.2；498K 解码 74.6 → **103.3 tok/s**，预填充 8,257 → **11,144 tok/s**；8K/100K 与 0.7.1 基本持平。

> **2026-12-06 更新**：补充 API Key（`--api-key-file`）、`--vision dynamic` 和 DSH 接入说明；启动脚本已同步。

---

## 1. 这套方案是什么

| 项 | 内容 |
|---|---|
| 引擎 | **Basalt 0.7.2**（Windows x64，CUDA 13） |
| 模型 | **官方 NVFP4 pack**：`jesdga/Qwen4-35B-A3B-Basalt` |
| 文件 | `Qwen4-35B-A3B-NVFP4.basalt`，34,384,266,479 字节（约 32 GiB） |
| 量化 | 校准 NVFP4 专家 + int8 dense/head + FP8 超连接 + IQ4_NL ngram |
| 附带 | vision、MTP drafter、DFlash 2 drafter（单卡默认） |
| 上下文 | 最大 1,048,576；实测 512K / 588K / 784K |
| 显存 | 加载后约 14.3–15.7 GB（与上下文配置有关） |
| 内存 | 专家分层约 7.2–8.4 GB 在 RAM |

这套方案的定位：**速度优先**。精度优先的 512K 方案见第 6 节（Strata Q8）。

---

## 2. 前置依赖

### 2.1 CUDA 13 运行库（必须）

Basalt 的 release archive **不带 CUDA 库**，需要把以下 DLL 放到 `bin\` 或 PATH：

```
cudart64_13.dll
cublas64_13.dll
cublasLt64_13.dll
```

来源：NVIDIA CUDA 13 redistributable 的 `cuda_cudart`、`libcublas` Windows 包，解压后取 `bin\x64\` 下的文件。

### 2.2 Python 3.12+

Basalt 的 server 是 Python 实现，需要：

```powershell
python -m pip install numpy jinja2 markupsafe regex pyyaml tqdm pillow pypdf psutil
```

验证：

```powershell
python -c "import numpy, jinja2, regex, yaml, tqdm, PIL, pypdf, psutil; print('ok')"
```

### 2.3 驱动

NVIDIA R580 或更新（CUDA 13 要求）。

---

## 3. 下载

### 3.1 Basalt 0.7.2

从 GitHub Releases 下载：

```
basalt-v0.7.2-windows-x64.zip
```

解压到例如 `<BASALT_DIR>`（本文命令用这个占位符）。

### 3.2 模型 pack

Hugging Face：

- <https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt>
- 国内镜像：<https://hf-mirror.com/jesdga/Qwen4-35B-A3B-Basalt>

用镜像下载（支持断点续传）：

```powershell
$url = 'https://hf-mirror.com/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt?download=true'
curl.exe -L -C - --retry 20 --retry-delay 5 --retry-all-errors -o "<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt" $url
```

校验大小：

```powershell
(Get-Item "<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt").Length   # 34384266479
```

（仓库 LFS 的 SHA256 为 `bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c249d2531fb`，需要时可用 `Get-FileHash` 核对。）

---

## 4. 启动

### 4.1 512K 上下文（日常推荐）

```powershell
cd <BASALT_DIR>
.\bin\basalt.exe serve "<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt" `
  --python python `
  --api-key-file "<KEY_FILE>" `
  --vision dynamic `
  --max-context 524288 `
  --kv int8 `
  --vram-reserve-mib 1536 `
  --max-running 1 `
  --port 8090
```

成功标志：

```
[server] Qwen4-35B-A3B  ctx=524288 kv=int8 reserve=1536MiB max-running=1 spec=8
[server] ready  http://127.0.0.1:8090/v1
```

### 4.2 1M 上下文配置（仅建议长文时开）

1M 配置需要更小的显存预留才能容纳更大的 prompt；但 16 GB 卡上仍然到不了满 1M：

```powershell
.\bin\basalt.exe serve "<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt" `
  --python python `
  --vision dynamic `
  --max-context 1048576 `
  --kv int8 `
  --vram-reserve-mib 352 `
  --max-running 1 `
  --port 8090
```

启动日志会显示：

```
[server] kv  0.1/11.9GiB cuda0 elastic slots=1
[server] slots  slots 1 × up to 1048576 ctx, others queue
```

### 4.3 验证

```powershell
Invoke-RestMethod http://127.0.0.1:8090/v1/models | ConvertTo-Json -Depth 3
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```

OpenAI 兼容端点：`http://127.0.0.1:8090/v1/chat/completions`（同时提供 Anthropic 兼容接口）。

---

### 4.4 API Key 与 DSH 接入

Basalt 默认不校验 Key。要给 DSH 用，建议打开校验：

1. 生成一行 key，存成文件（例如 `<KEY_FILE>`）；
2. 启动时加 `--api-key-file "<KEY_FILE>"`；此后 `/v1/*` 需要  
   `Authorization: Bearer <KEY>` 或 `x-api-key: <KEY>`；
3. DSH 的 `basalt` provider 配置：

```yaml
basalt:
  displayName: basalt
  apiKeyEnv: BASALT_API_KEY
  api: openai-completions
  baseURL: http://127.0.0.1:8090/v1
  models:
    - id: Qwen4-35B-A3B
      name: Qwen4-35B-A3B
      contextWindow: 524288
      maxTokens: 32768
      input:
        - text
        - image
```

4. 设置用户环境变量（新进程生效）：

```powershell
setx BASALT_API_KEY "<KEY>"
```

5. 重启 DSH，然后双击/运行 Basalt 启动脚本。

验证：

```powershell
# 不带 key：401
Invoke-RestMethod http://127.0.0.1:8090/v1/models

# 带 key：200
$k = (Get-Content "<KEY_FILE>" -Raw).Trim()
Invoke-RestMethod http://127.0.0.1:8090/v1/models -Headers @{ Authorization = "Bearer $k" }
```

> **图片输入必须加 `--vision dynamic`**；不加时服务端是 `images=off`，DSH 发图会报  
> `this server was started without image input (--vision)`。

---

## 5. 实测数据（RTX 5070 Ti 16 GB）

### 5.1 512K 配置，reserve 1536

| 输入 | 预填充 | 解码 | TTFT | 草稿接受 | 专家命中 |
|---|---:|---:|---:|---:|---:|
| 8K | 8,732 tok/s | 157.7 tok/s | 1.0 s | 61% | 96.3% |
| 100K | 14,900 tok/s | 169.8 tok/s | 6.8 s | 61% | 95.3% |
| 498K | 11,144 tok/s | 103.3 tok/s | 44.7 s | 71% | 77.2% |
| 588K | 5,615 tok/s | 38.1 tok/s | 105.8 s | 71% | 44.8% |

### 5.2 1M 配置，reserve 352

| 输入 | 预填充 | 解码 | TTFT | 草稿接受 | 专家命中 |
|---|---:|---:|---:|---:|---:|
| 784K | 2,330 tok/s | 62.9 tok/s | 337.9 s | 84% | 30.1% |

### 5.3 1M 配置的边界

| prompt tokens | 结果 |
|---:|---|
| 588,035 | 成功（reserve 1536） |
| 784,035 | reserve 1536：`KV pool has no room`；reserve 352：成功但预填充降到 2.3k tok/s |
| 980,035 | `KV pool has no room` |
| ~1,008,000 | 未测试；按 KV 池 11.9 GiB 推算不可行 |

**结论**：16 GB 卡上 `--max-context 1048576` 能启动，但实际可用的 prompt 上限大约在 **800K 以内**；日常建议 512K 配置，长文用 1M 配置并把 prompt 控制在 700–800K。

---

## 6. 与 Strata Q8 512K 的对比

Strata 那套（保留的精度方案）：Unsloth `UD-Q4_K_XL` GGUF + `engram-Q8_0` 表，512K，int8 KV，`--kv-resident 32768`，`--vram-reserve-mib 1536`，`effort: xhigh`，MTP 关闭，mmproj 走 CPU。

| 项 | Basalt 0.7.2 官方 pack | Strata Qwen3.8 IQ3_S（Qwen4 已退役） |
|---|---|---|
| 主权重 | 校准 NVFP4 + int8 dense/head | UD-Q4_K_XL GGUF |
| ngram/PLE 表 | IQ4_NL | **Q8_0（精度更高）** |
| 磁盘 | **约 32 GiB** | 约 77 GB（含 Q8 表） |
| 显存/内存 | ~14.3 GB + 7–8 GB RAM | ~14.4 GB 显存 |
| 预填充 | **8–12k tok/s（512K 内）** | 约 2.1–2.7k tok/s |
| 解码 | **148–159 tok/s（8K–100K）** | 约 145 tok/s（热身后） |
| 上下文 | 512K 可用；1M 配置可启动 | 512K |
| 草稿器 | DFlash2 默认开启 | MTP 关闭 |
| 视觉 | 引擎内 `--vision dynamic` | CPU mmproj |
| 交互 | CLI / OpenAI API | Strata 客户端 GUI |

**取舍**：

- **速度、长文、批量** → Basalt；
- **术语/专名精度** → Strata Q8（Q8 表对生僻词更稳）；
- 两者质量同一档，没有同口径的端到端对比；Basalt 官方对 BF16 的指标是 KLD 0.0721、top-1 93.71%。

---

## 7. 已知问题

- **1M 上下文在 16 GB 卡上名不副实**：能启动，但 prompt 超过约 800K 会被 KV 池拒绝；784K 能跑，但预填充只有约 2.3k tok/s。
- **CPU 无 AVX-512 警告**：i9-10850K 只有 AVX2，专家 kernel 走 AVX2，属正常。
- **0.7.2 的长上下文提速**：498K 解码从 74.6 提升到 **103.3 tok/s**，预填充从 8,257 提升到 **11,144 tok/s**；短上下文基本持平。
- 长上下文下专家命中率会明显下降（784K 时 30%），这是速度下降的主因。
- **图片输入需要 `--vision dynamic`**：不加时默认 `images=off`，请求图片会直接报错。
- **API Key 打开后**，所有 `/v1/*` 请求（包括 `/v1/models`）都要带 `Authorization: Bearer` 或 `x-api-key`。

---

## 8. 目录结构（示例）

```text
<BASALT_DIR>\
├─ bin\
│  ├─ basalt.exe
│  ├─ cudart64_13.dll
│  ├─ cublas64_13.dll
│  └─ cublasLt64_13.dll
├─ data\
├─ serve\
├─ tools\
└─ docs\

<MODEL_DIR>\
└─ Qwen4-35B-A3B-NVFP4.basalt
```

---

## 9. 参考

- Basalt：<https://github.com/jesdga95/basalt>
- 模型：<https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt>
- 模型架构文档：<https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md>
- 原始 NVFP4 检查点：<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>
