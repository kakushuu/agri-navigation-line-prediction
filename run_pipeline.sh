#!/bin/bash
# 收割边界导航线检测系统 - 完整流程脚本

set -e

# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate harvest_boundary_dection

cd /home/research/harvest_boundary_detection/PIDNet-main

echo "========================================="
echo "收割边界导航线检测系统"
echo "========================================="
echo ""

# 步骤 1: 训练 PIDNet 语义分割模型（如果还没训练）
if [ ! -f "output/agriculture/agriculture/pidnet_small_agriculture/best.pt" ]; then
    echo "步骤 1/4: 训练 PIDNet 语义分割模型..."
    python tools/train.py --cfg configs/agriculture/pidnet_small_agriculture.yaml
else
    echo "步骤 1/4: PIDNet 模型已存在，跳过训练"
fi

# 步骤 2: 准备导航线数据集
echo ""
echo "步骤 2/4: 准备导航线训练数据集..."
python tools/prepare_navi_line_data.py \
    --xml data/agriculture/JPEGImages/annotations.xml \
    --img_dir data/agriculture/JPEGImages \
    --model output/agriculture/agriculture/pidnet_small_agriculture/best.pt \
    --out_dir data/navi_line_dataset

# 步骤 3: 训练导航线回归模型
echo ""
echo "步骤 3/4: 训练导航线回归模型..."
python tools/train_navi_line.py \
    --data_dir data/navi_line_dataset \
    --output_dir output/naviline_model

# 步骤 4: 生成可视化 GIF
echo ""
echo "步骤 4/4: 生成可视化结果..."
python tools/generate_dl_naviline_gif.py

echo ""
echo "========================================="
echo "完成！结果保存在："
echo "  - 模型: output/naviline_model/best_naviline_model.pth"
echo "  - 可视化: vis_naviline_dl_gif/naviline_dl.gif"
echo "========================================="

