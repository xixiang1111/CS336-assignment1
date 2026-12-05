# M1 扩展实验：增量 BPE（B 版）与真实语料词表训练

- 姓名/学号：奚响/525033910013
- 代码 commit：A/C 版 `875fca4`，B 版 `1021f40`，扩展报告 `a49382e`
- 测试结果：`test_incremental.py` 9 passed；`compare` `equal: true`
## 1. 实现与验证

### 1.1 B 版代码
实现 `tokenizer_lab_code/incremental.py` 的 B1–B3：
- `build_index`：pair → 包含该 pair 的 word_id 集合，只记存在性，不记次数。
- `update_counts`：按 `count × frequency` 原地更新全局 pair 频次，归零项删除。
- `update_index`：按 before/after 的 pair 存在性增删 word_id，空集合删除。

### 1.2 测试
```bash
uv run pytest tokenizer_lab_tests/test_incremental.py -q
# 9 passed
```

### 1.3 A/B 一致性
小样本上逐轮比对：
```bash
uv run python -m tokenizer_lab_code.cli compare --cache var/m1/sample-counts.json --vocab-size 500 --debug --output var/m1/sample-check.json
# sample-check.json: "equal": true
```
A/B 在每轮 pair、频次、最终 vocab/merges 上完全一致。

## 2. TinyStories 10K 词表

- 数据：`data/TinyStoriesV2-GPT4-train.txt`（2.1G），special token `<|endoftext|>`
- 预分词：`--workers 2`，94.95 秒，59,933 unique pre-tokens，536,592,168 次出现
- B 版训练（`incremental`）：
  - merges：9743
  - 读缓存：0.025 秒
  - **BPE 训练：2.70 秒**
  - 峰值内存：120,184 KB（约 117 MB）
- 最长普通 token：`b' accomplishment'`，15 字节

## 3. OpenWebText 32K 词表

### 3.1 预处理问题与解决
本地 WSL 内存 15G，直接对 12G `owt_train.txt` 预分词时，`pretokenize.py` 单块读入触发 `MemoryError`（`--workers 1/2` 均复现）。

解决：用 `split -b 2G` 将 `owt_train.txt` 切成 6 块（5×2G + 1×1.2G），逐块预分词，再用 `merge_counts.py` 合并 `Counter`。

- 每块预分词约 90 秒，最后一块 48 秒
- 合并后：**6,601,894 unique pre-tokens，2,471,753,097 次出现**

### 3.2 B 版训练 32K
```bash
/usr/bin/time -v -o var/m1/owt-B-32k-resource.txt \
  uv run python -m tokenizer_lab_code.cli train --cache var/m1/owt-counts.json --variant incremental --vocab-size 32000 --output var/m1/owt-B-32k.json
```
- merges：31743
- 读缓存：4.38 秒
- **BPE 训练：410.9 秒（约 6.9 分钟）**
- 峰值内存：9,787,668 KB（约 9.3 GB）

### 3.3 最长 token 对比

| 语料 | 词表 | 最长普通 token | 含义 |
|---|---|---|---|
| TinyStories | 10K | `b' accomplishment'`（15 字节） | 高频英文单词，带前导空格 |
| OWT | 32K | `b'\xc3\x83\xc3\x82...'`（64 字节） | 网页文本中的 UTF-8 乱码重复序列（mojibake） |

OWT 的最长 token 是编码噪声的重复合并，反映网页语料的脏数据特征；TinyStories 的最长 token 是有意义的英文词，反映干净儿童故事语料的高频词模式。

## 4. 资源记录

| 实验 | 预分词耗时 | BPE 训练耗时 | 峰值内存 |
|---|---|---|---|
| TinyStories 10K（B 版） | 94.95 秒 | 2.70 秒 | 117 MB |
| OWT 32K（B 版） | 6 块合计约 8 分钟 | 410.9 秒 | 9.3 GB |

## 5. 限制与说明

- 本地 WSL 内存 15G，低于原作业 OWT 实验建议的 100GB RAM。全量 12G 预分词通过切分文件 + 合并缓存绕过框架单块读入问题，**训练仍使用全量 OWT 语料**。
- OWT 预分词的 6 块计数缓存和切分文件为中间产物，已清理；合并后的 `var/m1/owt-counts.json` 和 `var/m1/owt-B-32k.json` 保留。
- B 版与 A 版在样本上逐轮一致；全量上未跑 A 版，因为 A 版每轮重扫全部 pre-token，全量耗时不可接受。