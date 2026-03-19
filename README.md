# UAV-MemTune Clean Project

一个面向无人机任务生成与实验复现的整理版仓库。

这个仓库以 `01_main_code/UAV-MemTune` 为主运行代码，保留了主流程、实验脚本、配置和论文相关文档，适合继续开发、整理后上传 GitHub，或作为后续论文/项目复现的基础版本。

## 项目概览

`UAV-MemTune` 的主流程是一个从自然语言任务到飞行指令的端到端管线，核心链路包括：

1. 指令理解：将用户任务解析为结构化 mission IR
2. 目标检测：基于视觉模型做面向任务的目标检索
3. 目标 grounding：把语义目标映射到可执行的空间目标
4. 轨迹生成：把 grounded subtask 转换为飞行命令
5. 结果校验：对计划结果做规则校验与必要修复
6. 记忆复用：对历史任务和子任务结果做缓存与召回

这个 clean 版本已经移除了 baseline 对比代码和 baseline 评测脚本，当前仓库聚焦于主方法本身。

## 仓库结构

- `01_main_code/`
  主代码。实际入口在 `01_main_code/UAV-MemTune/src/main.py`
- `02_experiment_code/`
  保留下来的实验脚本、监控脚本和编排代码
- `03_experiment_results/`
  历史实验输出与分析结果
- `04_important_docs/`
  论文草稿、实验记录、图表与实现说明
- `05_configs/`
  训练、微调和自动化实验配置
- `06_adapters/`
  本地模型适配器/权重目录
- `07_data/`
  训练、评测和构造数据集

如果你的目标是上传 GitHub 并展示源码，重点关注：

- `01_main_code/UAV-MemTune`
- `02_experiment_code`
- `05_configs`
- `04_important_docs` 中你希望公开的内容

## 主代码目录说明

`01_main_code/UAV-MemTune` 是当前仓库里最重要的部分。

- `src/`
  CLI 入口
- `core/`
  系统编排、配置、异常定义
- `agents/`
  planner、coder、detector、memory、offline rehearsal 等核心 agent
- `grounding/`
  mission IR 到空间目标的 grounding 逻辑
- `schemas/`
  mission IR、inventory、plan 的 schema 归一化与校验
- `validators/`
  飞行计划验证
- `utils/`
  运行时工具与数据构造脚本

## 快速开始

建议在 `01_main_code/UAV-MemTune` 目录下运行主程序。

### 1. 安装依赖

```bash
cd 01_main_code/UAV-MemTune
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，至少填写：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
TEXT_MODEL_VERSION=qwen-max
VISION_MODEL_VERSION=qwen-vl-max
```

### 3. 运行主流程

标准模式：

```bash
python src/main.py "Inspect all buildings, then inspect the largest parking lot and hover 5 seconds at each."
```

离线 rehearsal 模式：

```bash
python src/main.py dream
```

默认输出：

- 飞行计划：`output/missions/`
- 标注图像：`output/identified/`
- 日志：`logs/`

## 运行前提

主代码默认依赖以下本地/外部条件：

- DashScope API key
- 默认配置文件：`01_main_code/UAV-MemTune/config/default_config.yaml`
- 默认图像路径：`./data/images/1.jpg`
- 可写输出目录：`./output`、`./logs`、`./data/memory`

如果你只想上传源码到 GitHub，而不是立刻完整运行实验，可以先保留代码与配置，不必上传本地数据、结果和权重。

## GitHub 上传建议

这个整理版仓库已经补了根目录 `.gitignore`，默认忽略以下不适合直接提交到公开源码仓库的内容：

- Python 缓存
- 运行日志与输出目录
- 本地实验结果
- adapter 权重
- 原始数据目录

也就是说，当前仓库更适合按“源码 + 主流程脚本 + 配置 + 文档”的方式上传。

## 当前状态

这是一个“整理后可继续维护”的工作仓库，不是完全从零重构的发布版。目标是：

- 保留主运行链路
- 清除明显废弃缓存和临时产物
- 移除 baseline 对比代码，聚焦主方法实现
- 让仓库结构足够清晰，便于继续开发和公开托管

如果后续要把它进一步打磨成正式开源仓库，下一步通常是：

1. 继续删减不打算公开的实验与论文内部材料
2. 补充 `LICENSE`
3. 增加更完整的复现说明和示例输入输出
4. 为关键模块补测试
