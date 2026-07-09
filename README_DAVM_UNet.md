# 程序说明

## 文件

- `davm_unet_complete.py`：模型、数据读取、训练、验证、测试和推理完整程序。

## 数据目录

数据集目录放置格式：

```text
data/
  train/
    images/
    masks/
  val/
    images/
    masks/
  test/
    images/
    masks/
```

图像和掩膜需同名，例如 `001.png` 对应 `001.png`。掩膜像素值应为类别索引：`0,1,2,3`。若做二分类，可设置 `--num-classes 2`，程序会把 `0/255` 掩膜映射为 `0/1`。

也可使用 CSV：

```csv
image,mask,split
images/a.png,masks/a.png,train
images/b.png,masks/b.png,val
```

运行时增加 `--split-csv split.csv`。

## 安装

```bash
conda env create -f environment.yml
conda activate davm_unet
```

`mamba-ssm` 和 `causal-conv1d` 用于大尺寸 SS2D 加速。

## 结构检查

```bash
python davm_unet_complete.py --mode smoke --image-size 64 --num-classes 4 --device cpu
```

期望输出形状为：

```text
input=(1, 3, 64, 64) output=(1, 4, 64, 64)
```

## 训练

单种子训练：

```bash
python davm_unet_complete.py \
  --mode train \
  --data-root data \
  --output-dir runs/davm_unet \
  --num-classes 4 \
  --image-size 512 \
  --batch-size 8 \
  --epochs 200 \
  --lr 1e-4 \
  --weight-decay 1e-5 \
  --warmup-epochs 5 \
  --patience 20 \
  --grad-clip 1.0 \
  --seeds 42
```

## 测试

```bash
python davm_unet_complete.py \
  --mode test \
  --data-root data \
  --checkpoint runs/davm_unet/seed_42/best.pt \
  --eval-split test
```

## 推理

单图：

```bash
python davm_unet_complete.py \
  --mode infer \
  --checkpoint runs/davm_unet/seed_42/best.pt \
  --input sample.png \
  --output-dir predictions
```

文件夹：

```bash
python davm_unet_complete.py \
  --mode infer \
  --checkpoint runs/davm_unet/seed_42/best.pt \
  --input images \
  --output-dir predictions
```

## 参考资料

- VM-UNet 官方仓库：<https://github.com/JCruan519/VM-UNet>
- Mamba 官方仓库：<https://github.com/state-spaces/mamba>
