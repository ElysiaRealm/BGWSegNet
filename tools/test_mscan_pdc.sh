#!/bin/bash

# 测试MSCAN_PDC模型的脚本

# 设置环境变量
export PYTHONPATH=$(pwd):$PYTHONPATH

# 默认参数
CONFIG="configs/segnext/segnext_t_pdc.py"
CHECKPOINT="work_dirs/segnext_t_pdc/latest.pth"
WORK_DIR="work_dirs/segnext_t_pdc"
GPUS=1
EVAL="mIoU"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --config)
            CONFIG="$2"
            shift
            shift
            ;;
        --checkpoint)
            CHECKPOINT="$2"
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
        --eval)
            EVAL="$2"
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
echo "检查点: $CHECKPOINT"
echo "工作目录: $WORK_DIR"
echo "GPU数量: $GPUS"
echo "评估指标: $EVAL"

# 创建工作目录
mkdir -p "$WORK_DIR"

# 启动测试
python tools/test.py \
    "$CONFIG" \
    "$CHECKPOINT" \
    --work-dir "$WORK_DIR" \
    --launcher pytorch \
    --gpus "$GPUS" \
    --eval "$EVAL" \
    --show-dir "$WORK_DIR/vis_pred"

echo "测试完成！"