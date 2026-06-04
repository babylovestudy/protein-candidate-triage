# 上海交大超算 GPU 微调全流程指南

> 适用：π 2.0 集群 / ARM 集群，Slurm 作业调度系统

---

## 目录

1. [交互模式 vs 作业提交模式：该用哪个](#1-模式选择)
2. [申请 GPU 资源](#2-申请-gpu)
3. [环境准备](#3-环境准备)
4. [提交微调作业](#4-提交微调作业)
5. [监控与调试](#5-监控与调试)
6. [常见问题](#6-常见问题)
7. [附录：Slurm 速查表](#7-附录)

---

## 1. 模式选择

### 交互模式（适合调试和初次使用）

**优点**：可以实时看到输出、报错了立刻改、适合不熟悉流程的阶段  
**缺点**：断连后任务丢失、占用终端、排队时干等  
**何时用**：第一次跑、改代码后验证、不确定参数是否正确

```bash
# 申请 1 块 GPU，4 小时交互式会话
srun -p gpu --gres=gpu:1 -c 8 --mem=32G -t 4:00:00 --pty bash
```

### 作业提交模式（适合正式训练）

**优点**：断连不影响训练、自动记录日志、可以同时提交多个实验  
**缺点**：需要写脚本、看不到实时输出（但可以用 `tail -f` 看日志）  
**何时用**：参数确定后、长时间训练、跑多个实验

```bash
# 提交一个作业脚本
sbatch job_finetune.sh
```

### 建议

**第一次**：用交互模式跑通流程（30 分钟内搞定）→ 确认代码能跑  
**之后**：全部用作业提交模式

---

## 2. 申请 GPU

### 先看看有哪些可用的分区和 GPU

```bash
# 查看所有分区（partition）
sinfo

# 查看 GPU 节点和空闲状态
sinfo -p gpu -o "%n %t %G %D %c %m"

# 查看你的账户配额
sacctmgr show assoc user=$USER format=account,partition,qos
```

### 交大常用的 GPU 分区

| 分区名 | GPU 型号 | 显存 | 每节点 GPU 数 | 建议用途 |
|---|---|---|---|---|
| `gpu` | V100 32G | 32GB | 4-8 | 通用 GPU 训练 |
| `gpu` | A100 40G | 40GB | 4-8 | 大模型训练 |
| `dgx` | V100/A100 | 32-80GB | 8 | 大规模分布式训练 |

> ⚠️ 具体分区名以 `sinfo` 输出为准。交大不同集群分区名可能不同。

### 申请资源的参数含义

```bash
srun -p gpu \            # partition: 分区名
     --gres=gpu:1 \       # 1 块 GPU
     -c 8 \               # 8 个 CPU 核心
     --mem=32G \           # 32GB 内存
     -t 4:00:00 \          # 最长运行 4 小时
     --pty bash            # 交互式 bash
```

| 参数 | 含义 | 你的项目建议值 |
|---|---|---|
| `-p` | 分区 | `gpu` |
| `--gres=gpu:N` | N 块 GPU | `1`（单卡够用） |
| `-c` | CPU 核数 | `8`（数据加载用） |
| `--mem` | 内存 | `32G`（ESM-2 35M 需要 ~16G） |
| `-t` | 时间限制 | `4:00:00` 调试 / `24:00:00` 正式训练 |

---

## 3. 环境准备

### 3.1 登录超算

```bash
ssh your_username@hpc.sjtu.edu.cn
# 或
ssh your_username@pi2.sjtu.edu.cn
```

### 3.2 克隆你的项目

```bash
cd ~/
git clone https://github.com/babylovestudy/protein-candidate-triage.git
cd protein-candidate-triage
```

### 3.3 创建虚拟环境并安装依赖

```bash
# 加载 Python 和 CUDA 模块（交大超算用 module 系统）
module load cuda/12.1
module load python/3.12

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate

# 安装 PyTorch（GPU 版）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装依赖
pip install -e ".[dev]"

# 验证 GPU 可用
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# 应该输出: True + 你的 GPU 型号
```

### 3.4 下载数据集

```bash
# 下载 2691 条序列的大数据集
python scripts/download_data.py --out data/processed/property_dataset_v2.csv
```

### 3.5 首次微调（交互模式测试）

```bash
# 申请 GPU 交互会话（如果还没申请）
srun -p gpu --gres=gpu:1 -c 8 --mem=64G -t 2:00:00 --pty bash

# 激活环境
source .venv/bin/activate

# 用默认配置跑 5 个 epoch 验证一切正常
python -m protein_triage.train_finetune --config configs/default.yaml
# 中断测试: Ctrl+C
```

如果报错，查看错误信息，通常是因为：
- 网络不通 → 尝试用 `HF_HUB_OFFLINE=1` 离线模式
- 模型未下载 → 先用 CPU 下载好再传上去
- 内存不足 → 减小 `batch_size` 或 `max_length`

测试通过后，`exit` 退出交互会话，准备正式作业。

---

## 4. 提交微调作业

### 4.1 创建作业脚本 `job_finetune.sh`

```bash
#!/bin/bash
#SBATCH -J esm2_finetune          # 作业名
#SBATCH -p gpu                    # 分区
#SBATCH --gres=gpu:1              # 1 块 GPU
#SBATCH -c 8                      # 8 CPU 核心
#SBATCH --mem=64G                 # 64GB 内存
#SBATCH -t 12:00:00               # 最多跑 12 小时
#SBATCH -o logs/%j.out            # 标准输出日志 (%j = 作业 ID)
#SBATCH -e logs/%j.err            # 错误日志
#SBATCH --mail-type=END,FAIL      # 作业结束或失败时发邮件
#SBATCH --mail-user=你的邮箱@sjtu.edu.cn

# ---- 环境设置 ----
module load cuda/12.1
source .venv/bin/activate
export HF_HUB_OFFLINE=1           # 离线模式，避免下载超时

# ---- 打印环境信息 ----
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start: $(date)"
echo "============================================"

# ---- 运行微调 ----
python -m protein_triage.train_finetune --config configs/default.yaml

# ---- 完成 ----
echo "============================================"
echo "End: $(date)"
echo "============================================"
```

### 4.2 创建日志目录，提交作业

```bash
mkdir -p logs
sbatch job_finetune.sh
# 输出: Submitted batch job 12345
```

### 4.3 查看作业状态

```bash
# 你的所有作业
squeue -u $USER

# 某个作业的详细信息
scontrol show job 12345

# 实时查看日志
tail -f logs/12345.out
```

### 4.4 如果要用 ESM-2 150M（需要 A100 40G）

把 `configs/default.yaml` 里的 `esm_model` 改成：

```yaml
features:
  esm_model: "facebook/esm2_t30_150M_UR50D"
  max_length: 150
```

然后作业脚本里内存和时间拉满：

```bash
#SBATCH --gres=gpu:A100:1        # 指定 A100
#SBATCH --mem=128G               # 150M 模型更大
#SBATCH -t 24:00:00
```

---

## 5. 监控与调试

### 5.1 关键命令速查

```bash
# 查看 GPU 使用率（在计算节点上）
nvidia-smi

# 实时监控（每秒刷新）
watch -n 1 nvidia-smi

# 查看作业预估开始时间
squeue --start -u $USER

# 取消作业
scancel 12345

# 查看作业的 CPU/内存使用
sacct -j 12345 --format=JobID,MaxRSS,MaxVMSize,Elapsed,State

# 查看过往作业
sacct -u $USER -S 2026-01-01 --format=JobID,JobName,State,ExitCode,Elapsed
```

### 5.2 训练过程中检查日志

```bash
# 看最后 50 行
tail -50 logs/12345.out

# 只看 epoch 信息
grep "Epoch" logs/12345.out

# 看是否在用 GPU
grep "cuda\|GPU\|device" logs/12345.out
```

### 5.3 如果作业排队很久

```bash
# 看分区有多少作业在排队
squeue -p gpu | wc -l

# 看每个用户占了多少资源
squeue -p gpu -o "%u %t" | sort | uniq -c | sort -rn

# 原因通常是：
# 1. 大家都在跑作业（正常）
# 2. 你申请的 GPU 型号太稀缺（试试降级到 V100）
# 3. 你申请的时间太长（短作业有优先权）

# 策略：申请短时间 + 多块普通 GPU 分批跑
#SBATCH -t 4:00:00              # 4 小时，优先调度
#SBATCH --gres=gpu:V100:1       # 不指定 A100
```

### 5.4 断点续训

你的微调代码（`train_finetune.py`）会保存最佳 checkpoint 到 `outputs/checkpoints/finetuned_best.pt`。如果作业被 kill 了：

1. 查看 `logs/12345.out` 确认已经跑到的 epoch
2. 修改 `configs/default.yaml` 中的 `training.epochs` 为剩余 epoch 数
3. 从 checkpoint 恢复：

```python
# 在 train_finetune.py 的 main() 中添加 --resume 支持
# 或手动加载 checkpoint 继续训练
```

简单做法：你的微调代码每次都从天开始训，但 checkpoint 会保存最佳模型。如果被 kill，直接重新提交，它会在前面的 epoch 上覆盖旧 checkpoint（除非中间某个 epoch 比之前更好）。

---

## 6. 常见问题

### Q: `sbatch` 提交后一直 `PD`（pending）状态

A: 说明资源不够，作业在排队。
- `squeue --start -j 12345` 看预估开始时间
- 尝试减少资源申请：`-t 2:00:00`、V100 代替 A100、1 块 GPU 代替 2 块
- 凌晨提交通常排队更短

### Q: 作业被 `TIMEOUT` 杀掉了

A: 训练时间超过了 `-t` 限制。
- 下一次提交时把 `-t` 设长一点
- 或者在代码里加 checkpoint + 断点续训逻辑

### Q: `CUDA out of memory`

A: GPU 显存不够。
- 减小 `batch_size`（`configs/default.yaml` → `training.batch_size: 4`）
- 减小 `max_length`（`configs/default.yaml` → `features.max_length: 128`）
- 换更大的 GPU（A100 40G/80G）
- 使用 `use_amp: true`（混合精度训练，节省 ~40% 显存）

### Q: 训练很慢，一个 epoch 要 10 分钟

A: 2691 条序列 × ESM-2 35M × 逐条 tokenize 确实不快。
- 检查 `nvidia-smi` 确认 GPU 利用率 > 80%
- 增大 `batch_size`（能用满 GPU 就尽量大）
- 使用混合精度（`finetune.use_amp: true`）
- 减少 `max_length`，很多蛋白序列在 200aa 以内
- DataLoader 的 `num_workers` 设为 4（`configs/default.yaml` 中添加）

### Q: 网络不通，模型下载不下来

A: 
```bash
# 方法 1：先在本地 CPU 环境下载好，打包传到超算
# 本地下载
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/esm2_t12_35M_UR50D')"
# 打包缓存
tar -czf esm_cache.tar.gz ~/.cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/
# scp 上传到超算
scp esm_cache.tar.gz your_username@hpc.sjtu.edu.cn:~/
# 超算上解压
tar -xzf esm_cache.tar.gz -C ~/.cache/huggingface/hub/

# 方法 2：作业里设置离线模式
export HF_HUB_OFFLINE=1
```

---

## 7. 附录：Slurm 速查表

| 命令 | 作用 |
|---|---|
| `sinfo` | 查看所有分区和节点状态 |
| `squeue -u $USER` | 查看自己的作业 |
| `squeue -p gpu` | 查看 GPU 分区队列 |
| `sbatch job.sh` | 提交作业脚本 |
| `srun --pty bash` | 交互式会话 |
| `scancel 12345` | 取消作业 12345 |
| `sacct -j 12345` | 查看作业 12345 的资源使用 |
| `scontrol show job 12345` | 查看作业 12345 的详细配置 |
| `seff 12345` | 查看作业 12345 的效率 |
| `tail -f logs/12345.out` | 实时查看日志 |
| `module avail` | 查看可用软件模块 |
| `module load cuda/12.1` | 加载 CUDA 模块 |

---

## 快速开始三步走

```bash
# 1. 登录 + 克隆
ssh your_username@hpc.sjtu.edu.cn
git clone https://github.com/babylovestudy/protein-candidate-triage.git
cd protein-candidate-triage

# 2. 申请交互 GPU 测试
srun -p gpu --gres=gpu:1 -c 8 --mem=32G -t 1:00:00 --pty bash
module load cuda/12.1 && source .venv/bin/activate
python -m protein_triage.train_finetune  # 跑几分钟验证
exit

# 3. 提交正式作业
sbatch job_finetune.sh
squeue -u $USER  # 确认作业在跑
tail -f logs/*.out  # 看日志
```
