# 本地 WSL 环境说明

## 1. 为什么需要用 WSL 运行

项目中的测试（如 `tests/test_tokenizer.py`）依赖 Linux 专属的标准库模块 `resource`（用于内存限制 `RLIMIT_AS`），Windows 原生 Python 不包含该模块，因此本项目在本地通过 **WSL2（Ubuntu）** 运行训练与测试。

---

## 2. 当前环境配置（缓存与虚拟环境均在 D 盘）

为了避免占用 C 盘空间，WSL 中的 `uv` 缓存与虚拟环境已全部配置到 D 盘：

- **WSL 发行版**：`Ubuntu`（WSL2，默认用户已通过 `/etc/wsl.conf` 设为 `root`）
- **Python 版本**：Ubuntu 自带 `Python 3.12.3`（`/usr/bin/python3`，满足 `pyproject.toml` 的 `>=3.12,<3.14` 要求）
- **`uv` 下载缓存目录**：`D:\大模型\uv缓存`（WSL 内路径：`/mnt/d/大模型/uv缓存`）
- **WSL 虚拟环境目录**：`D:\大模型\assignment1-basics-main\.venv-wsl`（与 Windows 下的 `.venv` 隔离，互不干扰）
- **性能分析工具**：已通过 `uv tool install py-spy` 安装 `py-spy`

### 已写入 WSL `/root/.bashrc` 的环境变量

```bash
# uv config (cache & venv on D drive)
export UV_CACHE_DIR="/mnt/d/大模型/uv缓存"
export UV_PROJECT_ENVIRONMENT=".venv-wsl"
export UV_PYTHON="/usr/bin/python3"
export UV_PYTHON_PREFERENCE="only-system"
export UV_DEFAULT_INDEX="https://mirrors.aliyun.com/pypi/simple/"
```

---

## 3. 代码与测试启动方式

### 方式一：在 WSL (`Ubuntu`) 终端中运行（推荐）

先进入项目根目录：

```bash
cd /mnt/d/大模型/assignment1-basics-main
```

#### 1) 运行单元测试
```bash
# 运行单个测试文件
uv run pytest tests/test_tokenizer.py
uv run pytest tests/test_train_bpe.py

# 运行全部测试
uv run pytest
```

#### 2) 运行 BPE 训练与评估脚本
项目已在 `cs336_basics/bash-start/` 下封装好启动脚本（会自动定位项目根目录）：

```bash
# 训练 TinyStories 10K 分词器
bash cs336_basics/bash-start/start-tinystories-bpe-train.bash

# 训练 OpenWebText 32K 分词器
bash cs336_basics/bash-start/start-owt-bpe-train.bash

# 采样 10 篇文档并评估压缩率 (bytes/token)
bash cs336_basics/bash-start/start-bpe-eval-compression.bash
```

#### 3) 带 `py-spy` 火焰图性能分析运行（含多进程子进程采样）
```bash
uv run py-spy record --subprocesses -o cs336_basics/results/profile_tinystories.svg -- \
  python cs336_basics/bpe_train.py --input_path data/TinyStoriesV2-GPT4-train.txt --vocab_size 10000 --name tinystories
```

---

### 方式二：在 Windows PowerShell 中直接调用 WSL 运行

无需手动切换终端，在 PowerShell 中加上 `wsl -d Ubuntu --cd "D:\大模型\assignment1-basics-main" -- bash -ic "..."` 前缀即可：

```powershell
# 运行测试
wsl -d Ubuntu --cd "D:\大模型\assignment1-basics-main" -- bash -ic "uv run pytest tests/test_tokenizer.py"

# 运行训练 / 评估脚本
wsl -d Ubuntu --cd "D:\大模型\assignment1-basics-main" -- bash -ic "bash cs336_basics/bash-start/start-tinystories-bpe-train.bash"
wsl -d Ubuntu --cd "D:\大模型\assignment1-basics-main" -- bash -ic "bash cs336_basics/bash-start/start-bpe-eval-compression.bash"
```

> **说明**：使用 `bash -ic`（交互式 bash）是为了自动加载 `/root/.bashrc` 中的 `uv` 环境变量和 `PATH`。

---

## 4. 常见问题与排查

### 1) 提示 `uv: command not found` 或进入 `#` 提示符
- **进了 `sh` 而不是 `bash`**：如果终端提示符是 `#` 且报 `-sh: uv: not found`，执行下面两行切回 `bash`：
  ```sh
  export HOME=/root
  exec bash
  ```
- **误进了其他用户（如 `dev`）**：`uv` 和环境变量配置在 `root` 下。在 PowerShell 中确认并重置默认用户为 `root`：
  ```powershell
  wsl -d Ubuntu -u root -- sed -i 's/default=dev/default=root/' /etc/wsl.conf
  wsl --shutdown
  ```

### 2) 跑大语料（如 `owt_train.txt`）时 WSL 崩溃退出（退出代码 1）
WSL2 默认只分配 Windows 一半物理内存（约 7.6 GiB），处理 11.9 GB 语料时容易触发 OOM。可在 `C:\Users\31467\.wslconfig`（没有则新建）中调大内存，并将虚拟内存（Swap）放到 D 盘：

```ini
[wsl2]
memory=12GB
swap=16GB
swapFile=D:\\大模型\\wsl-swap.vhdx
```

保存后在 PowerShell 执行 `wsl --shutdown` 重启 WSL 生效；同时也可适当调小 `cs336_basics/bpe_train.py` 的 `ProcessPoolExecutor` 并发数或增大 `num_chunks` 以降低单次峰值内存。

### 3) 后续新增依赖包
直接在 WSL 项目目录下运行 `uv sync` 或 `uv add <包名>`，下载缓存仍会保存在 `D:\大模型\uv缓存`，虚拟环境仍写入 `.venv-wsl`。
