# rmarker

从书页照片中自动识别荧光笔标注的文字，导出为 Markdown 文件。

## 快速开始

```bash
# 安装
uv sync

# 使用
uv run rmarker process page1.jpg page2.jpg -o notes.md

# 仅检测黄色和粉色标注，开启预览
uv run rmarker process *.jpg --colors yellow pink --preview

# 使用自定义配置
uv run rmarker process scan.jpg -c my_config.toml

# 验证配置文件
uv run rmarker validate rmarker.toml
```

## 命令参考

### `process` — 处理图片

```text
rmarker process [OPTIONS] IMAGES...
```

| 参数 | 说明 |
|------|------|
| `IMAGES...` | 一张或多张书页照片（JPEG/PNG），按页码顺序传入 |
| `-o, --output` | 输出 Markdown 文件路径，默认 `highlights.md` |
| `-c, --config` | TOML 配置文件路径（可选，内置默认值） |
| `--colors` | 仅检测指定颜色，如 `--colors yellow pink` |
| `--no-deskew` | 关闭透视校正 |
| `--no-orient` | 关闭自动方向检测 |
| `--preview` | 保存带标注框的预览图 |
| `--preview-dir` | 预览图存放目录，默认 `./previews` |

### `validate` — 验证配置文件

```bash
rmarker validate ./my_config.toml
```

## 配置文件

默认配置文件 `rmarker.toml` 定义了所有可调参数。你可以复制后修改，通过 `-c` 指定。

```toml
[preprocessing]
deskew = true           # 透视校正：将倾斜书页拉正
auto_orient = true      # 自动方向检测：修正竖拍/倒拍
clahe_clip_limit = 2.0  # CLAHE 对比度增强强度
clahe_tile_grid = [8, 8]

[colors.yellow]          # 每种颜色一个配置块
label = "黄色标注"
hsv_lower = [22, 50, 100]  # HSV 下限，顺序: [H, S, V]
hsv_upper = [38, 255, 255]  # HSV 上限
markdown_style = "bold"     # Markdown 样式: bold/italic/code/quote/none
priority = 1

[colors.pink]
label = "粉色标注"
hsv_lower = [150, 30, 100]
hsv_upper = [175, 255, 255]
markdown_style = "italic"
priority = 2

# ... green, blue 同理

[detection]
merge_horizontal_gap = 10  # 水平方向相邻框合并距离 (px)
merge_vertical_gap = 5     # 垂直方向相邻框合并距离 (px)
min_area_ratio = 0.0001    # 最小高亮区域占比（过滤噪点）

[ocr]
lang = "ch"                # OCR 语言: ch / en
use_angle_cls = true       # PaddleOCR 内建角度分类
det_db_thresh = 0.3        # 文本检测阈值
det_db_box_thresh = 0.5    # 文本框阈值

[export]
page_separator = "---"             # 页间分隔线
include_page_numbers = true        # 每段标注前加页码
page_number_format = "**[p.{page}]**"  # 页码格式

[advanced]
save_intermediate = false  # 是否保存中间处理结果（调试用）
progress_bar = true        # 显示进度条
```

### 颜色样式映射

不同颜色标注在 Markdown 中的默认格式：

| 颜色 | 样式 | 输出效果 |
|------|------|----------|
| 黄色 | `bold` | `**重要论点**` |
| 粉色 | `italic` | `*术语定义*` |
| 绿色 | `code` | `` `关键词` `` |
| 蓝色 | `quote` | `> 引用内容` |

### 自定义 HSV 阈值

不同品牌的马克笔颜色有差异，光源也会影响色相。调整 `hsv_lower` / `hsv_upper` 后使用 `--preview` 模式验证检测效果：

```bash
uv run rmarker process test.jpg -c my_config.toml --preview
```

工具会生成 `previews/preview_test.jpg`，标注框颜色对应不同的马克笔颜色。

## 输出示例

```markdown
# 标注摘录

生成时间: 2026-06-02 15:30:00
源文件: page42.jpg, page43.jpg

---

**[p.page42.jpg]**

**知识管理是将碎片信息转化为结构化认知的过程。**

*隐性知识* 是指难以用语言表达的直觉、经验和洞察。

> “我们知道的远比我们能说的多。” —— Polanyi, 1966

---

**[p.page43.jpg]**

`知识图谱` 是一种用图结构表示实体及其关系的知识表示方法。
```

## 原理简介

### 处理流水线

```
输入图片 (JPEG/PNG)
  │
  ├─ [1] 去噪        ── Non-Local Means 降噪，保留文字边缘
  ├─ [2] 方向校正    ── Hough Line 检测主导线条方向，自动旋转
  ├─ [3] 透视校正    ── Canny 边缘检测 → 四点变换 → 拉正书页
  ├─ [4] 对比度增强  ── CLAHE 局部自适应直方图均衡化
  │
  ├─ [5] 颜色分割    ── RGB → HSV → 按颜色阈值二值化
  │                  ── 形态学闭运算 填充文字"空洞"
  │                  ── 轮廓检测 → BoundingBox
  ├─ [6] 区域合并    ── Union-Find 合并邻近/重叠的框
  │
  ├─ [7] OCR 识别    ── 按 BoundingBox 裁剪原图 → PaddleOCR
  ├─ [8] 后处理      ── 去重、按位置排序、文本清洗
  │
  └─ [9] Markdown导出 ── 按页分组 → 颜色→样式映射 → 写文件
```

### 高亮检测原理

荧光笔标注的核心特征：**文字区域有特定颜色的底色**。程序通过以下步骤检测：

1. **HSV 颜色空间**：相比 RGB，HSV 对光照变化更鲁棒，颜色阈值更好设定
2. **形态学闭运算**：用宽水平核（15×5）闭合文字字符间的间隙，把中空的高亮区域变成实心色块
3. **Union-Find 合并**：同一行被割裂的多个色块聚合成一个完整句子框，避免 OCR 产生碎片

### 透视校正原理

手机拍摄的书页通常有倾斜和透视变形：

```
        实际书页               照片                   校正后
      ┌─────────┐        ╱─────────╲            ┌─────────┐
      │ 文字内容 │   →   │ 文字内容   │     →    │ 文字内容 │
      └─────────┘        ╲─────────╱            └─────────┘
```

1. Canny 算法检测图片中的边缘
2. 查找最大四边形轮廓（即书页边界）
3. 四点透视变换将四边形映射为矩形

### 自动方向校正

PaddleOCR 首选方案 + Hough Line 降级方案：

- **PaddleOCR 角度分类器**（`use_angle_cls=true`）：识别文本方向，处理 0°/90°/180°/270° 旋转
- **Hough Line Transform**（降级）：统计图片中线条的主导角度，若接近 90° 说明图片是竖拍的

## 常见调优

### 标注检测不准确

1. 先用 `--preview` 模式查看检测框位置
2. 调整 `[colors.<name>]` 中的 `hsv_lower` / `hsv_upper`：
   - **标注重叠过多**（框太大）→ 缩小 HSV 范围，降低 S/V 下限
   - **漏检部分标注** → 扩大 HSV 范围，提高 S/V 上限
3. 调整 `[detection]` 中的 `merge_horizontal_gap` 和 `merge_vertical_gap`

### OCR 识别率低

1. 确保照片清晰，不抖动
2. 增大 `clahe_clip_limit` 提升对比度
3. 调整 OCR 语言：中文书用 `lang = "ch"`，英文书用 `lang = "en"`
4. 调整 `det_db_thresh`（降低=更敏感，更容易检测到文字）

## 技术栈

| 组件 | 技术 |
|------|------|
| 图像处理 | OpenCV (Canny, CLAHE, 形态学, 轮廓检测) |
| OCR | PaddleOCR (中英文识别, 角度分类) |
| CLI | Typer + Rich |
| 配置 | TOML |
| 包管理 | uv |

## 许可证

MIT
