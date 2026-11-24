# 数据与分词器文件

本目录对应本地已有的 11 个文件，总计 15,686,861,779 字节。四个较小的词表及合并规则文件直接纳入 Git；完整备份通过本仓库 Releases 中的 `data-2026-11-24` 版本提供。

| 文件 | 用途 |
| --- | --- |
| `tiny_vocab.pkl`、`tiny_merges.pkl` | TinyStories 分词器的词表和合并规则 |
| `owt_vocab.pkl`、`owt_merges.pkl` | OpenWebText 分词器的词表和合并规则 |
| `TinyStoriesV2-GPT4-train.txt`、`TinyStoriesV2-GPT4-valid.txt` | TinyStories 原始训练与验证文本 |
| `owt_train.txt`、`owt_valid.txt` | OpenWebText 原始训练与验证文本 |
| `tiny_train.npy`、`tiny_valid.npy` | 已编码的 TinyStories Token ID 数组 |
| `owt_valid.npy` | 已编码的 OpenWebText 验证数据 |

归档保留上述全部文件，包含已在 Git 中保存的四个 `.pkl` 文件。`manifest.json` 记录原始文件与归档分卷的大小和 SHA-256 校验值。

## 下载和还原

1. 在仓库 Releases 页面打开 `data-2026-11-24`。
2. 下载全部 `data-2026-11-24.tar.gz.partNNN` 附件及 `manifest.json`。
3. 按编号从小到大，以二进制方式将分卷拼接成 `data-2026-11-24.tar.gz`。不能用文本拼接方式处理。
4. 对照 `manifest.json` 校验分卷及完整归档的 SHA-256。
5. 在项目根目录解压合并后的归档。归档内部保留 `data/` 路径，会还原原始文件名；如本地已有文件，请先保留需要的版本。

Windows 自带 `tar` 可用于解压：

```powershell
tar -xzf data-2026-11-24.tar.gz
```

单个分卷不能单独解压。原始文件合计约 15.7 GB，下载、拼接和解压还需要额外磁盘空间。

## 结果版本说明

这些文件是本机现有数据及处理结果的备份，上传日期不代表词表训练日期。备份不会重新执行 BPE 训练或数据编码。

词表、合并规则、Token ID 数组和模型检查点需要配套使用。更换词表后，即使词表大小不变，也不能直接假定旧 `.npy` 与新词表兼容。
