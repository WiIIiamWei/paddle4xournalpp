# paddle4xournalpp

把 PDF / 图片的 OCR 文本层写回 PDF（配合 xournalpp 导出流程）。

## 安装

默认只装 CPU 后端（OpenVINO），不含任何 CUDA 依赖：

```bash
uv sync
```

NVIDIA GPU 机器上选一种 CUDA 安装方式：

```bash
uv sync --extra cuda          # 仅 onnxruntime-gpu（约 240 MB），用系统 CUDA 13.x + cuDNN 9
uv sync --extra cuda-bundled  # onnxruntime-gpu + pip 自带的 NVIDIA 运行时库，无需系统 CUDA
```

`onnxruntime-gpu` 版本与 CUDA 运行时强绑定：lock 里的 1.32 需要 CUDA 13.x + cuDNN 9；
CUDA 12 环境请改为 `onnxruntime-gpu<1.23`。`cuda-bundled` 的版本已在 `uv.lock` 里固定，
重复安装或断网安装都直接命中 `~/.cache/uv` 中的 wheel 归档：

```bash
uv sync --extra cuda-bundled --offline   # 0.3s 完成，无下载
```

## 使用

```bash
uv run pdf-ocr -i input.pdf -o output.pdf
```

后端按设备选择，也可以强制指定：

| `--device` | 行为 |
|---|---|
| `auto`（默认） | 未装 CUDA 依赖时用 OpenVINO CPU；装了 CUDA 但运行时不可用则**报错**，不静默回落 |
| `cpu` | 强制 OpenVINO CPU |
| `cuda` | 强制 CUDA，任何一步不可用都报错 |

装了 CUDA 后端（`--extra cuda` 或 `cuda-bundled`）但 CUDA/cuDNN 库加载失败、或 onnxruntime
把 session 降级到 CPU 时，程序直接退出并指出缺失的库，避免你以为在用显卡其实在跑 CPU。
确实想用 CPU 就显式加 `--device cpu`。

页面和图片按 `--max-page-px`（默认 2000，最长边；0 关闭分块）切成重叠的小块分别 OCR，
内存占用与页面尺寸解耦。PDF 中已经有可选中文本的页面默认跳过，`--force-ocr` 强制重跑 OCR。

## 作为全局命令安装

`uv tool install` 会为 `pdf-ocr` 建独立环境（不共享项目 `.venv`，也不读 `uv.lock`），
在项目目录执行；extras 直接跟在路径后：

```bash
uv tool install --force .                  # CPU（OpenVINO）
uv tool install --force '.[cuda]'          # CUDA，用系统 CUDA 13 + cuDNN 9
uv tool install --force '.[cuda-bundled]'  # CUDA，NVIDIA 运行时由 pip 提供
uv tool install --force -e .               # 可编辑，源码改动立即生效
```

同一个工具名只能存在一个版本，切换就是重装（`--force`）；`uv tool list` 查看当前状态，
`uv tool uninstall paddle4xournalpp` 删除。

工具环境独立解析依赖，会拿到比 `uv.lock` 更新的版本。要复现项目锁定版本，导出后约束安装：

```bash
uv export --no-hashes --extra cuda-bundled -o /tmp/reqs.txt
uv tool install --force '.[cuda-bundled]' --with-requirements /tmp/reqs.txt
```
