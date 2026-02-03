#!/bin/bash

# 训练MSCAN_PDC模型的脚本

# 设置环境变量
export PYTHONPATH=$(pwd):$PYTHONPATH

# 默认参数
CONFIG="configs/segnext/segnext_t_pdc.py"
WORK_DIR="work_dirs/segnext_t_pdc"
GPUS=1
SEED=0

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --config)
            CONFIG="$2"
            shift
            shift
            ;;
        --work-dir)
            WORK_DIR="$2"
            shift
            shift
            ;;
        --gpus)
            GPUS="$2"
            shift
            shift
            ;;
        --seed)
            SEED="$2"
            shift
            shift
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# 打印参数
echo "配置文件: $CONFIG"
echo "工作目录: $WORK_DIR"
echo "GPU数量: $GPUS"
echo "随机种子: $SEED"

# 创建工作目录
mkdir -p "$WORK_DIR"

# 启动训练
python tools/train.py \
    "$CONFIG" \
    --work-dir "$WORK_DIR" \
    --seed "$SEED" \
    --launcher pytorch \
    --gpus "$GPUS"

echo "训练完成！"