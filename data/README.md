# 数据与分词器文件

本仓库保存四个词表及合并规则文件，另通过 [数据 Release](https://github.com/wyr7738-arch/assignment1-basics-main/releases/tag/processed-data-2026-11-24) 提供三个 `.npy` 编码结果。原始语料不上传，下载链接见下方。

| 文件 | 用途 | 保存位置 |
| --- | --- | --- |
| `tiny_vocab.pkl`、`tiny_merges.pkl` | TinyStories 词表和合并规则 | Git 与 Release |
| `owt_vocab.pkl`、`owt_merges.pkl` | OpenWebText 词表和合并规则 | Git 与 Release |
| `tiny_train.npy`、`tiny_valid.npy` | TinyStories 训练与验证 Token ID 数组 | Release |
| `owt_valid.npy` | OpenWebText 验证 Token ID 数组 | Release |

归档包含上述七个文件，解压后合计 1,226,096,204 字节。`manifest.json` 记录各文件及压缩归档的大小和 SHA-256。

## 下载和还原处理结果

1. 打开上方数据 Release，下载全部三个 `processed-data-2026-11-24.tar.gz.partNNN` 附件与 `manifest.json`。
2. 按清单核对每个分卷的大小与 SHA-256，然后按编号以二进制方式拼接成 `processed-data-2026-11-24.tar.gz`，不能使用文本拼接。
3. 用 `Get-FileHash -Algorithm SHA256 processed-data-2026-11-24.tar.gz` 核对完整归档，应与清单的 `archive.sha256` 一致。
4. 将归档放到项目根目录，执行 `tar -xzf processed-data-2026-11-24.tar.gz`。内部已保留 `data/` 路径。解压会覆盖同名文件，请先保存需要保留的本地版本。
5. 还原后可按清单继续核对七个文件的 SHA-256。

在三个分卷所在目录，可用 PowerShell 拼接。此操作会拒绝覆盖已有的完整归档：

```powershell
$parts = @(Get-ChildItem -File 'processed-data-2026-11-24.tar.gz.part???' | Sort-Object Name)
if ($parts.Count -ne 3) { throw '需要下载全部三个分卷' }
$output = [IO.File]::Open((Join-Path $PWD 'processed-data-2026-11-24.tar.gz'), [IO.FileMode]::CreateNew)
try {
    foreach ($part in $parts) {
        $inputFile = [IO.File]::OpenRead($part.FullName)
        try { $inputFile.CopyTo($output) } finally { $inputFile.Dispose() }
    }
} finally { $output.Dispose() }
```

完整压缩归档为 674,404,284 字节。分卷不能单独解压。

## 原始语料下载

从以下来源下载，将文本放入本项目 `data/` 目录。OpenWebText 下载后需要解压 `.gz`。

- [TinyStories 训练集](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt)
- [TinyStories 验证集](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt)
- [OpenWebText 训练集（gzip）](https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz)
- [OpenWebText 验证集（gzip）](https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz)

## 结果版本说明

这些文件是本机现有处理结果的备份，上传日期不代表词表训练日期；上传没有重新执行 BPE 训练或数据编码。现有 OpenWebText 分词器使用验证集训练，不能视为使用完整训练集完成的实验。

词表、合并规则、Token ID 数组和模型检查点需要配套使用。更换词表后，即使词表大小不变，也不能直接假定旧 `.npy` 与新词表兼容。本次上传校验只确认传输完整性，不确认历史编码结果与词表的兼容性。
