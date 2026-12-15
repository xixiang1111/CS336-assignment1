# M1 报告

- 姓名/学号：奚响/525033910013；环境：Python 3.12.16，PyTorch 2.11.0+cu130，CUDA True；CPU：AMD Ryzen 9 8945HX with Radeon Graphics。
- 代码 commit：A/C 版 `875fca4`，B 版 `1021f40`。
- 验收命令与结果：`uv run python -m lab_tools.check m1` → 49 passed；`uv run pytest tokenizer_lab_tests/test_incremental.py -q` → 9 passed。
- 语料：TinyStories 2.1G，目标词表 10000，实际 10000（merges 9743）。前几轮合并按频次与 tie-break 规则，示例：`(b'a', b'a')` 在 `Word((b'a', b'a', b'a'), 3)` 中贡献 6 次。
- **tiny 语料前几轮合并 trace**（`tokenizer_lab_data/tiny.txt`，vocab_size=280，23 merges）：`h+e -> he`、`t+he -> the`、`a+n -> an`、`a+t -> at`、`a+a -> aa`、`' '+the -> ' the'`、`\xef+\xbc -> ...`（UTF-8 多字节字符的字节被合并）、`l+o -> lo`、`l+lo -> llo`、`he+llo -> hello`。小词表及 trace 见 `var/m1_submission/tiny-tokenizer.json`。
- `aaa` 的统计与合并：`count_pairs` 对 `(a,a,a)` 每个相邻位置计 `frequency`，得 `(a,a): 6`；`merge_sequence` 从左到右不重叠合并，`(a,a,a)` 合并 `(a,a)` 得 `(aa,a)`，不是 `(a,aa)` 或 `(aaa,)`。
- tie-break 与 merge rank：`select_pair` 平局按 `(left, right)` 元组字典序取较大者，与插入顺序无关；编码时按 `merge_ranks` 的训练顺序（rank 越小越优先），不是按频次或最长匹配。
- 中文、emoji、特殊 token：roundtrip 测试覆盖空串、`hello world!`、`你好🙂`、`a\n\n b`、`<eot>你好<eot>`；`decode` 先 `b"".join` 再 UTF-8 `errors="replace"`，避免跨 token 多字节字符乱码。
- 为什么 roundtrip 不能独立证明编码正确：roundtrip 只证明 encode→decode 可逆，不能证明 merge rank 顺序、tie-break、特殊 token 边界等细节正确；这些由 `test_c1_rank_not_frequency_or_longest_match`、`test_special_longest_and_no_cross_boundary_merge` 等单独验证。
- 选做 B 版：`test_incremental.py` 9 passed；`compare` 小样本 `equal: true`；TinyStories 10K B 版训练 2.70 秒、峰值内存 117 MB；OWT 32K B 版训练 410.9 秒、峰值内存 9.3 GB。
- 选做原规模训练：TinyStories 10K（train 2.1G，valid 22M，BPE vocab 10000，merges 9743）；OWT 32K（全量 12G 切 6 块预分词合并，vocab 32000，merges 31743）；模型文件 `var/m1/tinystories-B-10k.json`、`var/m1/owt-B-32k.json`。
- 选做原规模训练耗时：TinyStories 预分词 94.95 秒、BPE 2.70 秒、峰值 117 MB；OWT 预分词 6 块合计约 8 分钟、BPE 410.9 秒、峰值 9.3 GB；`/usr/bin/time -v` 记录，CPU 为 AMD Ryzen 9 8945HX with Radeon Graphics（WSL），预分词 `--workers 2`。
- 选做语料分析：TinyStories 最长普通 token `b' accomplishment'`（15 字节，高频英文词带前导空格）；OWT 最长 `b'\xc3\x83\xc2...'`（64 字节，UTF-8 乱码重复）；跨语料差异反映网页脏数据与干净儿童故事的词汇分布。