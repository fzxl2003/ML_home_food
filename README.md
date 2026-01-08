# 菜系识别

本仓库包含多模型集成训练和 LLM 辅助纠错推理流程：
- 训练与集成：`ensemble.py` 会并行运行 `model1`、`model1_1`、`model2`、`model2_1`、`model3`、`model3_1` 并进行加权投票融合。
- LLM 纠错：`llm_resolve.py` 会对集成后存在分歧的样本进行 LLM 解析与纠偏。

## 环境准备

1) 创建基础环境

```bash
conda env create -f environment.yml
conda activate home_food
```

2) 安装 PyTorch 

根据需要安装对应版本的 PyTorch（尽量安装2.3.1版本），需保证具备CUDA支持

## 数据准备

将数据文件放置在项目根目录下的 `data/` 文件夹：
- 训练集：`data/train.json`
- 测试集：`data/test.json`


## 训练与集成

从仓库根目录执行：

```bash
python ensemble.py 
```

- 输出文件：
  - 集成提交：`./submission_ensemble.csv`
  - 分歧样本统计：`./disagreement_stats.csv`


## LLM 纠错推理

在完成集成后，使用 LLM 对分歧样本进行纠错：

```bash
python llm_resolve.py
```

- 需要自行部署ollama服务，部署后根据实际调整 URL、模型名等参数。


