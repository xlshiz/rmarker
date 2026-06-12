# Research: rmarker 项目优化建议

## Summary

rmarker 是一个从书页照片中识别荧光笔标注并导出 Markdown 的工具。经代码审查和分析，该项目在**性能、算法准确率、代码质量和可维护性**四个方面存在显著的优化空间。核心瓶颈是 PaddleOCR 逐区域调用的性能开销和缺乏并行处理；算法层面 OCR 应使用增强后的图像而非原图；工程层面缺少测试和类型检查是最大的可维护性风险。

---

## Findings

### 1. 性能瓶颈 — OCR 逐区域调用 vs 全局推理

**问题**: `pipeline.py` 对每个检测到的标注区域独立调用 `ocr.recognize_region(image, (x, y, w, h))`，即每次先裁剪再 OCR。PaddleOCR 每次调用都有模型推理的固定开销（text detection + recognition），大量小区域重复调用会导致严重的性能退化。

**优化方案**:
- **方案 A（推荐）**: 在整图上运行一次 PaddleOCR（它内部已含文本检测），然后检查每个检测到的文本框是否落在高亮区域内。避免 N 次独立推理。
- **方案 B**: 将所有裁剪区域拼接成一张大图（或 batch），一次推理。PaddleOCR 的 Python API 本身不支持 batch 输入，但可以通过 `multiprocessing` 创建多个 OCR 实例并行处理。

**参考**: PaddleOCR Issue #9544 讨论指出单图单次调用是主要性能瓶颈，多进程并行是社区推荐的加速方案。

### 2. 算法缺陷 — OCR 使用原图而非增强图

**问题**: `pipeline.py` 第 77-81 行对 `image`（原始图像）做 CLAHE 增强得到 `enhanced`，但第 85 行 OCR 调用时传入的是 `image`（原图），而非 `enhanced`。

```python
enhanced = enhance_contrast(image, ...)  # 增强
regions = detect_highlights(image, ...)   # 检测用原图（颜色准确）
# ...
ocr.recognize_region(image, ...)          # ❌ OCR 用原图，而非 enhanced
```

**影响**: CLAHE 能显著提高文字与背景的对比度，OCR 在低对比度原图上的识别率会降低，尤其在光照不均或纸张泛黄的情况下。

**优化方案**: 将 OCR 调用改为 `ocr.recognize_region(enhanced, ...)`。检测仍用原图以保证颜色准确性，但 OCR 用增强图。

### 3. 性能瓶颈 — 串行图像处理无并行

**问题**: `process_images()` 用一个简单的 `for page_idx, img_path in enumerate(iterable)` 循环顺序处理所有图片。对于几十上百页的书籍，每个页面都要经过去噪 → 方向校正 → 透视校正 → CLAHE → HSV 分割 → 形态学 → OCR 等完整流程，CPU 利用率极低（单核）。

**优化方案**:
- 使用 `concurrent.futures.ProcessPoolExecutor` 或 `multiprocessing.Pool` 并行处理多页图片。
- 注意 PaddleOCR 模型加载是重量级操作，每个进程应复用同一个模型实例（通过 `initializer` 或进程本地单例）。
- 参考 PyImageSearch 的 OpenCV multiprocessing 教程。

### 4. 性能瓶颈 — 区域合并 O(n²) 比较

**问题**: `merge.py` 中的 `merge_regions()` 对同色框做两两比较（`O(n²)`），当一页有大量高亮碎片时（常见于密集标注的书页），比较次数会急剧增长。

```python
for i in range(n):
    for j in range(i + 1, n):
        if _should_merge(boxes[i], boxes[j], h_gap, v_gap):
            union(i, j)
```

**优化方案**:
- 先按 Y 坐标排序，只比较垂直距离在 `v_gap` 范围内的相邻框（近似 O(n log n) + O(n·k)）。
- 或用 `scipy.spatial.cKDTree` 做空间近邻搜索。
- 或使用 `scipy.cluster.hierarchy.fcluster` 基于距离的层次聚类。

### 5. 准确率 — 缺少 OCR 置信度过滤

**问题**: `ocr.py` 中 `recognize_region()` 直接取 `line[1][0]`（文本），丢弃了 `line[1][1]`（置信度）。这意味着即使是低置信度的误识别结果也会被输出。

```python
text = line[1][0]   # 只取文本
# line[1][1] 是置信度，被忽略
```

**优化方案**: 增加 `min_confidence` 参数（默认 0.5），过滤掉置信度低于阈值的识别结果。可通过配置暴露给用户调节。

### 6. 兼容性 — Python 3.10 不支持 tomllib

**问题**: `pyproject.toml` 声明 `requires-python = ">=3.10"`，但 `config.py` 使用 `import tomllib`——该模块仅在 Python 3.11+ 中可用。在 Python 3.10 环境下会直接 ImportError 崩溃。

**优化方案**:
```python
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pip install tomli
```
并在 `pyproject.toml` 的 dependencies 中添加 `tomli >= 2.0; python_version < "3.11"`。

### 7. 代码质量 — 零测试覆盖率

**问题**: 项目依赖中列出了 `pytest>=8.0`，但 `tests/` 目录下没有发现任何测试文件。核心逻辑（HSV 分割、区域合并、透视校正、方向检测）没有任何单元测试。

**风险**: 修改 HSV 阈值、合并算法或透视变换逻辑时无法保证回归正确性，尤其在不同光照/纸张/拍摄条件的真实场景下。

**优化方案**: 
- 为 `detection/highlight.py` 的 `detect_highlights` 和 `_expand_v_bboxes` 添加测试（用合成图像）。
- 为 `merge.py` 的 `merge_regions`、`_should_merge`、`_iou` 添加测试。
- 为 `deskew.py` 的透视校正添加测试（用已知四点变换的合成图像）。
- 使用 `pytest-cov` 跟踪覆盖率。

### 8. 代码质量 — 配置原地修改

**问题**: `config.py` 的 `apply_cli_overrides()` 直接修改传入的 `AppConfig` 对象。这在多次调用或复用配置时可能导致副作用。

**优化方案**: 使用 `dataclasses.replace()` 或 `copy.deepcopy()` 创建配置的副本再修改。或在 `AppConfig` 上实现 `__copy__` / `__deepcopy__` 方法。

### 9. 算法鲁棒性 — Deskew 失败无日志

**问题**: `deskew.py` 在未找到四边形轮廓时返回 `None`，`pipeline.py` 仅做 `if deskewed is not None: image = deskewed` 静默跳过，用户不知道透视校正失败。

**优化方案**: 添加 `console.print("[yellow]⚠ 未能检测到书页边界，跳过透视校正[/yellow]")` 日志。

### 10. 功能缺失 — 不支持断点续传

**问题**: 处理 100 页时，如果在第 80 页失败（如图片损坏），用户必须从头重新开始所有处理。中间结果全部丢失。

**优化方案**: 
- 每处理完一页就写入临时的 `.jsonl` 或 `.pickle` 缓存文件。
- 支持 `--resume` 参数跳过已处理的页面。
- 或使用 SQLite 作为中间存储。

### 11. 依赖臃肿 — PaddlePaddle 体积过大

**问题**: PaddlePaddle 完整安装约 800MB-1.5GB（含 CUDA 支持），对一个 CLI 工具来说过于庞大。用户仅为了提取标注就需要安装整个深度学习框架。

**优化方案**: 
- 考虑替代 OCR 引擎：如 **EasyOCR**（基于 PyTorch，更轻量）、**Surya OCR**（最新，高精度）、或 **Tesseract**（无深度学习依赖，但对中文支持较弱）。
- 或提供可选依赖组：`pip install rmarker[gpu]` vs `pip install rmarker[cpu]`。
- 或使用 PaddleOCR 的轻量 `mobile` 模型系列（默认已经是 mobile，但整体框架仍大）。

### 12. 功能缺失 — 无类型检查/代码格式化

**问题**: 项目没有 `mypy`、`ruff` 或 `black` 配置。部分函数缺少类型注解（如 `_should_merge` 中的局部变量）。

**优化方案**: 在 `pyproject.toml` 中添加 `[tool.mypy]`, `[tool.ruff]` 配置，并设置为 CI 检查的一环。

---

## Sources

### 关键来源
- **rmarker 源码分析** (`/home/shixl/workdir/python/rmarker`) — 通过全面阅读所有 12 个源文件获得的一手分析结论
- **OpenCV Performance Measurement** (docs.opencv.org) — OpenCV 官方性能优化指南，提及 `cv.getTickCount`、利用缓存局部性等优化方法
- **PaddleOCR Parallel Inference** (paddleocr.ai) — PaddleOCR 多设备并行推理官方文档
- **PaddleOCR Issue #9544** (github.com/PaddlePaddle/PaddleOCR) — 社区讨论单 GPU 下多图并行推理的方案和限制
- **PyImageSearch Multiprocessing with OpenCV** (pyimagesearch.com) — OpenCV 多进程并行处理图像的实践指南
- **fastNlMeansDenoising** OpenCV 文档 — 当前使用的去噪方法，计算开销较大，可考虑替代方案

### 未使用的原因
- 部分搜索结果仅涉及通用的颜色检测教程，与 rmarker 的具体架构不直接相关，已排除

---

## Gaps

1. **实际性能基准数据缺失**: 未能通过 profiling（如 `cProfile`、`py-spy`）获取各阶段的真实耗时分布。建议下一步用 10-20 张真实书页照片 benchmark，确认 OCR 是否确实是最慢环节。
2. **PaddlePaddle 替代方案的精度对比**: 未测试 EasyOCR / Surya / Tesseract 在中文荧光笔标注场景下的识别率。建议用标准测试集做 A/B 测试。
3. **OCR 用原图 vs 增强图的量化对比**: 未通过实验验证 CLAHE 增强对 OCR 准确率的具体提升幅度。
4. **多进程 PaddleOCR 的稳定性**: 社区报告指出 `multiprocessing` + PaddleOCR 存在一些序列化和 GPU 内存竞争问题，需要实际测试验证。

---

## Supervisor coordination

无需协调。已完成全面的代码审查和研究，可以直接交付优化建议报告。
