# 收割边界导航线检测系统

基于 PIDNet 语义分割和深度学习回归的农业机械导航线预测系统。

## 项目结构

```
PIDNet-main/
├── configs/              # 配置文件
├── models/               # PIDNet 模型定义
├── datasets/             # 数据集加载器
├── utils/                # 工具函数
├── data/                 # 数据目录
│   ├── agriculture/      # 农业数据集
│   │   ├── JPEGImages/  # 原始图像
│   │   ├── labels/      # 分割标注
│   │   └── annotations.xml  # 导航线标注
│   └── navi_line_dataset/   # 导航线训练数据
├── output/               # 训练输出
│   ├── agriculture/      # PIDNet 分割模型
│   └── naviline_model/   # 导航线回归模型
├── tools/
│   ├── train.py                    # PIDNet 分割模型训练
│   ├── prepare_navi_line_data.py   # 准备导航线数据集
│   ├── train_navi_line.py          # 导航线回归模型训练
│   ├── generate_dl_naviline_gif.py # 可视化生成 GIF
│   ├── visualize_agriculture.py    # 分割结果可视化
│   └── eval.py                     # 模型评估
├── convert_labels_to_index.py      # 标签转换
└── generate_data_list.py           # 生成数据列表
```

## 使用流程

### 1. 训练 PIDNet 语义分割模型

```bash
conda activate harvest_boundary_dection
cd PIDNet-main
python tools/train.py --cfg configs/agriculture/pidnet_small_agriculture.yaml
```

### 2. 准备导航线数据集

使用训练好的 PIDNet 模型提取未收割区域 mask，结合 annotations.xml 中的 crop_row 标注：

```bash
python tools/prepare_navi_line_data.py \
    --xml data/agriculture/JPEGImages/annotations.xml \
    --img_dir data/agriculture/JPEGImages \
    --model output/agriculture/agriculture/pidnet_small_agriculture/best.pt \
    --out_dir data/navi_line_dataset
```

### 3. 训练导航线回归模型

```bash
python tools/train_navi_line.py \
    --data_dir data/navi_line_dataset \
    --output_dir output/naviline_model
```

### 4. 可视化结果

生成 4 面板可视化 GIF：
- 左上：原始图像
- 右上：原始图像 + 预测线（红色虚线）+ 真值线（黄色虚线）+ 未收割区域（半透明绿色）
- 左下：PIDNet 完整分割结果
- 右下：未收割区域 mask（绿色）vs 其他区域（灰色）

```bash
python tools/generate_dl_naviline_gif.py
```

输出：`vis_naviline_dl_gif/naviline_dl.gif`

## 技术方案

### 两阶段架构

1. **Stage 1: PIDNet 语义分割**
   - 输入：RGB 图像 (1080×1920)
   - 输出：8 类分割 mask
     - 0: background (灰色)
     - 1: gross (绿色)
     - 2: harvest_area (橙黄色)
     - 3: obstacle (红色)
     - 4: person (黄色)
     - 5: tail_road (蓝色)
     - 6: unharvested_area (深绿色) ★ 关键类别
     - 7: vehicle (品红色)

2. **Stage 2: NaviLineRegressor 导航线回归**
   - 输入：未收割区域二值 mask (256×512)
   - 输出：导航线参数 [x_top, x_bottom] (归一化到 0-1)
   - 架构：5 层 CNN + 全局平均池化 + 3 层 MLP
   - 损失函数：MSE Loss

### 与传统方法对比

传统方法（V1-V7）使用形态学处理、轮廓拟合、Hough 变换等，容易受到个别突出玉米株的影响。

深度学习方法通过学习整体未收割区域的全局特征，能更鲁棒地预测导航线的整体趋势。

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- CUDA 11.0+ (GPU 训练)
- OpenCV 4.5+

## 参考

- PIDNet: https://github.com/XuJiacong/PIDNet
- 相关论文方法：SCNN, UFLD, PolyLaneNet (车道线检测)

