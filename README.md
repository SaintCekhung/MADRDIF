# MADRDIF

用于交通速度空间插值，支持 METR-LA、PEMS-BAY、PEMS04 和 PEMS08。

## 环境配置

使用 Python 3.9 和支持 CUDA 的 GPU。安装依赖。

```sh
python -m pip install -r requirements.txt
```

## 数据准备

将交通数据和路网文件放入 `data/` 下对应的数据集目录。测试节点划分已随代码提供。

## 运行

在项目根目录运行 `python run.py` 可预览实验计划。以 PEMS04 为例，运行以下命令开始训练。

```sh
python -m madrdif.training.training_loop --dataset pems04 --patience 40
```

其他数据集和消融实验的参数见 `configs/benchmark_configs/`。
