# CS336 大语言模型基础实现

基于 Stanford CS336 Assignment 1 的学习与实现项目，涵盖字节级 BPE 分词器、Transformer 语言模型，以及训练、验证和检查点保存流程。作业说明见 [课程讲义](./cs336_assignment1_basics.pdf)。

## 已实现模块

- **BPE 训练**：多进程预分词、字节对频次统计、受影响片段索引维护、词表与合并规则生成。
- **分词器**：编码与解码、特殊标记处理、迭代编码、压缩率及吞吐量统计。
- **Transformer**：Linear、Embedding、RMSNorm、SwiGLU、RoPE、因果多头自注意力和语言模型输出头。
- **训练工具**：交叉熵、AdamW、预热与余弦学习率调度、梯度裁剪、批次采样及检查点保存和加载。
- **训练入口**：命令行参数、训练与验证循环、实验记录和训练曲线绘制。

已有实现不代表全部作业实验已完成，测试状态以实际运行结果为准。

## 目录说明

| 路径 | 内容 |
| --- | --- |
| `cs336_basics/bpe.py` | BPE 训练与预分词 |
| `cs336_basics/tokenizer.py` | 分词器、编码统计与数据保存 |
| `cs336_basics/model.py` | 模型组件和训练基础工具 |
| `cs336_basics/train.py` | 语言模型训练入口 |
| `cs336_basics/plot_train.py` | 训练曲线绘制 |
| `tests/` | 单元测试、参考快照和测试样本 |
| `data/` | 词表、合并规则、编码结果下载及原始语料链接 |

## 环境配置

### 安装依赖
项目使用 `uv` 管理环境与依赖。请先参考 [uv 安装说明](https://github.com/astral-sh/uv#installation) 安装工具；环境管理方式见 [uv 文档](https://docs.astral.sh/uv/guides/projects/#managing-dependencies)。Python 版本范围与依赖来源以 `pyproject.toml` 和 `uv.lock` 为准。

在项目根目录运行现有脚本时使用：
```sh
uv run <python_file_path>
```
`uv` 会按需创建并使用项目环境。训练入口参数可通过 `uv run python -m cs336_basics.train --help` 查看。

### 运行单元测试


```sh
uv run pytest
```

测试通过 [tests/adapters.py](./tests/adapters.py) 调用本项目实现。可单独运行 `uv run pytest tests/test_train_bpe.py` 检查 BPE。部分内存测试依赖 Linux 的 `resource` 能力，在 Windows 下可能跳过。Windows 终端如遇默认编码问题，可设置当前进程的 `PYTHONUTF8=1` 后重试。

## 数据与分词器

四个较小的 `.pkl` 文件直接保存在 `data/` 中。四个 `.pkl` 和三个 `.npy` 的压缩归档保存在同一仓库的 Releases；原始语料通过下方来源下载。处理结果的获取和还原步骤见 [数据说明](./data/README.md)。

备份保存本机已有的处理结果，上传不会重新训练词表或重新编码数据。已有 OpenWebText 分词器实验使用验证集，不能视为使用完整训练集完成的实验。词表、合并规则、Token ID 数组及模型检查点需要保持配套。

### 原始数据来源

以下为课程原有的 TinyStories 与 OpenWebText 下载方式：

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

