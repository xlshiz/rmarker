# rmarker 设计文档

## 1. 概述

`rmarker` 是一个命令行工具，输入手机拍摄的书页照片，自动检测荧光笔标注的句子，通过 OCR 识别出文字，按页和颜色组织后导出为 Markdown 文件。

### 1.1 设计目标

- **零样本训练**：基于颜色分割 + 形态学，无需标注数据
- **鲁棒性强**：处理手机拍照常见的倾斜、透视、光照不均问题
- **中文优先**：基于 PaddleOCR，支持中英文混排识别
- **可配置**：TOML 配置文件调优 HSV 阈值，适配不同品牌马克笔
- **低依赖门槛**：`uv sync` 一键安装，CLI 开箱即用

---

## 2. 架构总览

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI (typer)                          │
│                  process / validate                          │
├─────────────────────────────────────────────────────────────┤
│                     pipeline.py                              │
│  串联预处理 → 检测 → 识别 → 后处理 → 导出                      │
├──────────┬──────────────┬──────────────┬────────────────────┤
│preproc   │ detection    │ recognition  │ export              │
│──deskew  │──highlight   │──ocr         │──markdown           │
│──orient  │──merge       │──postprocess │                     │
│──enhance │              │              │                     │
├──────────┴──────────────┴──────────────┴────────────────────┤
│                       config.py                              │
│   TOML 加载 / 默认值 / CLI 覆盖                               │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 模块职责

| 模块 | 文件 | 职责 |
|------|------|------|
| CLI | `cli.py` | 命令行入口，参数解析，调用 pipeline |
| 配置 | `config.py` | Dataclass 定义 + TOML 反序列化 + CLI 覆盖合并 |
| 流水线 | `pipeline.py` | 编排所有处理阶段，单页逐个处理，进度显示 |
| 预处理 | `preprocessing/deskew.py` | Canny 边缘 → 四点透视变换 |
| 预处理 | `preprocessing/orient.py` | Hough Line 方向检测 + 旋转修正 |
| 预处理 | `preprocessing/enhance.py` | NLM 去噪 + CLAHE 对比度增强 |
| 检测 | `detection/highlight.py` | HSV 阈值分割 + 形态学 + 轮廓提取 |
| 检测 | `detection/merge.py` | Union-Find 空间聚类合并相邻框 |
| 识别 | `recognition/ocr.py` | PaddleOCR 封装，懒加载，区域裁剪识别 |
| 识别 | `recognition/postprocess.py` | 去重、按位置排序、文本清洗 |
| 导出 | `export/markdown.py` | 按页分组，颜色→样式映射，写入 .md |

---

## 3. 核心算法

### 3.1 高亮区域检测

**目标**：在一张书页照片中，找到所有被荧光笔涂抹过的句子区域。

**核心思路**：荧光笔本质上是在文字上叠加了一层半透明的颜色。利用颜色空间分割 + 形态学操作定位这些区域。

```
BGR 原图
  │
  ├─ [1] 转 HSV 色彩空间
  │      HSV 比 BGR 对光照更鲁棒，颜色阈值更好设定
  │
  ├─ [2] 对每种配置的颜色，cv2.inRange(hsv, lower, upper)
  │      得到二值掩码：标注区域=255(白)，非标注区域=0(黑)
  │
  ├─ [3] 形态学闭运算 (CLOSE)
  │      问题：标注区域内包含文字，文字是深色，
  │           在掩码中形成空洞，一个句子被割裂成碎片
  │      解决：用宽水平核 (15×5) 闭合，填充字符间隙
  │
  ├─ [4] 形态学开运算 (OPEN)
  │      去除小噪点和孤立像素
  │
  ├─ [5] 水平膨胀 (DILATE)
  │      核 (20×3)，连接同一行相邻的标注片段
  │
  └─ [6] 轮廓检测 + 外接矩形
         cv2.findContours → cv2.boundingRect
         过滤：宽度/高度 < 1.2 的剔除（竖条噪声）
         添加 3px 垂直边距作为 OCR 余量
```

**关键设计决策**：

- 所有形态学操作仅在掩码上执行，不影响原图（原图保留给 OCR）
- 垂直膨胀核很小（3px），避免合并不同行
- 水平膨胀核很大（20px），连接同一行被标点符号或字符间距打断的片段

### 3.2 区域合并 (Union-Find 聚类)

形态学操作后，同一行仍可能被分成多个框（如两段标注之间有未标注文字）。

```
合并前:    合并后:
┌───────┐ ┌───────┐              ┌───────────────────────┐
│ 标注A  │  空白  │ 标注B  │  →  │      标注A   空白  标注B      │
└───────┘ └───────┘              └───────────────────────┘
```

**合并条件**：

1. 两个框在垂直方向上属于同一行（y 坐标差值 ≤ 5px）
2. 水平间距 ≤ `merge_horizontal_gap`（默认 10px）
3. 或者两个框有重叠（IoU > 0）

合并后 OCR 一次性识别整行，避免句子被从中截断。

### 3.3 透视校正

手机拍摄的书页常常因拍摄角度而产生透视变形和旋转。

```
步骤:
1. Canny 边缘检测 (阈值 50/150)
2. 查找外轮廓，按面积排序（书页通常是最大的轮廓）
3. approxPolyDP 多边形逼近，找四边形
4. order_corner_points 四个角点排序 (TL, TR, BR, BL)
5. getPerspectiveTransform + warpPerspective 拉正
```

**容错设计**：
- 检测不到四边形 → 跳过校正，用原图继续
- 多个候选四边形 → 取最大的（书页轮廓）

### 3.4 自动方向校正

两种方案，按优先级降级：

| 方案 | 原理 | 适用 |
|------|------|------|
| PaddleOCR 角度分类器 | OCR 模型内建的文字方向识别 | 首选 |
| Hough Line Transform | 检测图片中线条的主导角度 | 降级/fast path |

Hough Line 降级方案：如果检测到大量线条角度在 70°-110° 范围，说明文字是竖排的（图片横拍），需要旋转 90°。

```
角度接近 0° 或 180° → 文字已水平，无需旋转
角度接近 90°           → 文字竖直，旋转 90°
```

---

## 4. 数据流

### 4.1 流水线数据传递

```
Page                   Pipeline
Object                 States
──────                 ──────

  │
  ▼
np.ndarray ──┬── deskew ──────────► np.ndarray
(BGR)       │   (可选)
             ├── orient ─────────► np.ndarray
             │   (可选)
             └── enhance ────────► numpy.ndarray
            (CLAHE, 仅用于检测)

  │
  ▼
list[ (color, x, y, w, h) ]  ←── highlight.py
list[ (color, x, y, w, h) ]  ←── merge.py
         │
         ▼
list[HighlightedLine]        ←── ocr.py + postprocess.py
         │
         ▼
output.md                   ←── markdown.py
```

### 4.2 HighlightedLine 数据结构

```python
@dataclass
class HighlightedLine:
    text: str          # 识别出的文字
    page_index: int    # 来源页面索引（对应输入图片顺序）
    color: str         # 标注颜色名 ("yellow", "pink", ...)
    y_position: int    # 垂直像素坐标（用于排序）
    confidence: float  # OCR 置信度（预留，当前未使用）
```

---

## 5. 配置系统

### 5.1 配置加载优先级

```
CLI 参数覆盖 (--no-deskew, --colors, etc.)
        │ 高于
        ▼
TOML 配置文件 (-c my_config.toml)
        │ 高于
        ▼
内置默认值 (config.py 中的 DEFAULT_COLORS)
```

### 5.2 配置数据模型

```
AppConfig
├── PreprocessingConfig   (deskew, auto_orient, clahe_*)
├── dict[str, ColorConfig]  (每个颜色的 HSV 阈值 + 样式)
├── DetectionConfig       (merge_gap, min_area)
├── OcrConfig             (lang, thresholds)
├── ExportConfig          (separator, page_numbers)
└── AdvancedConfig        (save_intermediate, progress_bar)
```

---

## 6. 技术选型理由

| 问题 | 候选方案 | 最终选择 | 理由 |
|------|----------|----------|------|
| OCR 引擎 | Tesseract / PaddleOCR / EasyOCR | PaddleOCR | 中文识别准确率最高，支持角度分类，文档布局分析 |
| 颜色检测 | RGB阈值 / HSV阈值 / 深度学习 | HSV 阈值 | 简单、可配置、零训练，HSV 比 RGB 对光照更鲁棒 |
| 形态学 | 膨胀/腐蚀/开闭运算 | 闭+开+水平膨胀 | 三段式组合：先闭(填洞)→开(去噪)→膨胀(连接) |
| 区域合并 | IoU / 空间聚类 | Union-Find | 处理动态合并的经典数据结构，O(n²) 对小数据集足够 |
| CLI 框架 | argparse / click / typer | typer | 类型提示驱动，自动生成 help，与 Rich 集成好 |
| 包管理 | pip / poetry / uv | uv | 速度快 10-100x，TOML 原生支持，依赖解析可靠 |

---

## 7. 扩展方向 (Roadmap)

- [ ] **GPU 加速**：PaddleOCR 启用 GPU 推理以加速批量处理
- [ ] **交互式颜色校准**：`rmarker calibrate` 命令，选取图片区域自动计算 HSV 阈值
- [ ] **多页合并**：识别跨页的标注（句子上半在 p42，下半在 p43）
- [ ] **竖排文字支持**：适配古籍/日语竖排书的标注检测
- [ ] **PDF 直接导入**：绕过拍照流程，直接处理 PDF 中的高亮
- [ ] **GUI 模式**：可选的可视化界面用于参数调试和结果审查
- [ ] **置信度过滤**：根据 PaddleOCR 返回的置信度过滤低质量识别结果
