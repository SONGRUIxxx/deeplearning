# 深度学习课程作业汇总

> 课程：深度学习（Deep Learning）
> 姓名：宋睿轩　学号：2354172
> 技术栈：Python · PyTorch · CUDA · torchvision

本仓库汇总了《深度学习》课程的全部作业成果，包括 **4 份实验报告**、**3 份学术讲座听讲报告**、**1 份课程论文讲解汇报** 以及 **21 篇课程相关参考文献**。

| 类别 | 内容 | 位置 |
| --- | --- | --- |
| 课程实验（4 个） | 实验一 开发环境搭建 · 实验二 AlexNet · 实验三 ResNet · 实验四 SimpleRNN | `project/` |
| 学术讲座听讲报告（3 份） | 12-08 刘泽鹏《数控机床刀具磨损在线监测方法与应用》 · 12-14 钱靖《Augmented Intelligence for Human-in-the-Loop Interactive Systems》 · 12-21 刘洋《具身多媒体计算》 | `report/1.pdf`、`report/2.pdf`、`report/3.pdf` |
| 论文讲解汇报（1 份） | DriveMoE（CVPR 2026）原论文讲解 PPT，共 23 页 | `report/DriveMoE.pptx` |
| 相关参考文献（21 篇） | CVPR / ICLR 等 CV 方向论文，含 DriveMoE 原文 | `paper/` |

## 仓库结构

```
deeplearning/
├── project/                                  # 实验一 ~ 实验四报告（PDF）
│   ├── 实验一_开发环境搭建.pdf
│   ├── 实验二_AlexNet实验报告.pdf
│   ├── 实验三_ResNet实验报告.pdf
│   └── 实验四_SimpleRNN实验报告.pdf
├── report/                                   # 学术讲座听讲报告与论文讲解汇报
│   ├── 1.pdf                                 # 讲座听讲报告：数控机床刀具磨损在线监测方法与应用
│   ├── 2.pdf                                 # 讲座听讲报告：Augmented Intelligence for Human-in-the-Loop Interactive Systems
│   ├── 3.pdf                                 # 讲座听讲报告：具身多媒体计算（提交副本 2354172宋睿轩.pdf）
│   └── DriveMoE.pptx                         # 论文讲解汇报：DriveMoE（CVPR 2026，23 页）
├── paper/                                    # 课程相关参考文献 21 篇（01.pdf ~ 21.pdf，08.pdf 为 DriveMoE 原文）
└── README.md
```

## 实验环境

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 5070（12 GB 显存），驱动 610.88 |
| CPU / 内存 | 18 逻辑核 / 32 GB |
| Python 环境 | conda 虚拟环境 `deeplearning`（Python 3.11.18） |
| 深度学习框架 | PyTorch 2.11.0+cu128、torchvision 0.26.0（CUDA 12.8） |
| 主要依赖 | numpy、matplotlib、scikit-learn、tqdm、Pillow |

> 说明：RTX 5070 为 Blackwell 架构（计算能力 sm_120），需要 CUDA 12.8 及以上版本的 PyTorch（cu128）才能调用 GPU，因此环境中安装的是 cu128 版本。

环境搭建：

```bash
conda create -n deeplearning python=3.11 -y
conda activate deeplearning
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib scikit-learn tqdm Pillow
```

---

## 一、课程实验

### 实验一：开发环境搭建

**目标**：搭建 Python + PyTorch 深度学习环境，熟悉张量、自动求导与训练流程，并运行经典模型示例。

- 使用 Anaconda 创建 `deeplearning` 虚拟环境（Python 3.11），安装 PyTorch 2.11.0+cu128；验证 CUDA 可用，并在 GPU 上完成 2000×2000 矩阵乘法。
- 运行 8 个经典示例程序：

| 示例 | 结构 | 主要结果 |
| --- | --- | --- |
| 线性回归 | `nn.Linear(1, 1)` + MSE + SGD | 60 epoch，loss 0.5392 → 0.3183 |
| 逻辑回归 | `nn.Linear(784, 10)` + 交叉熵 | MNIST 测试准确率 82.99% |
| MLP | 784 → 500 → 10 + ReLU | 97.85% |
| CNN | Conv → BN → ReLU → MaxPool + 全连接 | 98.87% |
| RNN | 两层 LSTM（hidden=128）+ 全连接 | 97.67% |
| VAE | Encoder → 重参数化 → Decoder（BCE + KL） | 训练 15 epoch，输出采样与重构对比图 |
| GAN | 生成器 + 判别器对抗训练 | 200 epoch，最终 d_loss ≈ 0.97，g_loss ≈ 1.19 |
| ResNet 分类 | 预训练 ResNet-18 迁移到 MNIST | 5 epoch，测试准确率 97.8% |

**主要问题与处理**：Git Bash 中 conda 未加入 PATH（用完整路径调用）；MNIST 默认镜像下载慢（并行从镜像下载并放入缓存目录）；无 GUI 环境下 `plt.show()` 阻塞（改用 Agg 后端 + `savefig`）；模型在 GPU 而输入在 CPU（`x.to(model.device)`）；示例 ResNet 原设 1000 epoch 过长（调整为 5 epoch）。

### 实验二：CNN Applications — AlexNet

**数据集**：`flower_photos`，共 3670 张、5 类（daisy 633、dandelion 898、roses 641、sunflowers 699、tulips 799），按 10% 验证集划分，得到 train 3306 张 / val 364 张。

**模型与训练**：AlexNet（5 卷积 + 3 全连接，约 1460 万参数），单 GPU 版本 Conv1 为 48 通道；输入 224×224，随机裁剪 + 水平翻转 + 归一化；Adam（lr=0.0002），交叉熵损失，训练 10 epoch，保留验证准确率最优的权重。

- 10 epoch 最优验证准确率 **71.4%**；对一张郁金香图片预测，`tulips` 概率 0.922，预测正确。

**额外作业 1：训练轮数影响（10 / 20 / 50 / 100 epoch）**

| epoch | train_loss | best val_acc |
| --- | --- | --- |
| 10 | 0.827 | 71.4% |
| 20 | 0.638 | 78.6% |
| 50 | 0.406 | 81.9% |
| 100 | 0.283 | 84.3% |

train_loss 单调下降，但 val_acc 后期增速明显放缓并出现震荡（0.75~0.82），呈现过拟合特征：模型参数多（1460 万）而训练数据少（3306 张），且未使用早停。

**额外作业 2：数据切分比例影响**

将训练集比例改为 50%（每类约 1833 张训练、364 张验证），用 4 个随机种子各训练 10 epoch，最优 val_acc 分别为 0.668 / 0.651 / 0.651 / 0.604，**均值 64.4%、标准差约 2.4%、极差约 6.3 个百分点**——数据量减半使准确率下降约 7 个百分点，且切分随机性带来显著波动。

### 实验三：CNN Applications 2 — ResNet

**数据集**：5 类花卉（Lilly 百合、Lotus 荷花、Orchid 兰花、Sunflower 向日葵、Tulip 郁金香），共 4999 张；按 8:2 分层划分（随机种子 42）得到 train 3999 张 / val 1000 张。MNIST 转换为 ImageFolder 结构（train 50000 / val 10000 / test 10000），以 `Grayscale(3)` 复制通道后缩放到 224×224，训练时关闭水平翻转（会破坏数字语义）。

**Q1：残差块实现与结构框图**

补全 `BasicBlock` 与 `Bottleneck` 的前向传播：主分支学习残差 F(x)，输出 F(x) + x；当通道数或尺寸不一致时，用 1×1 卷积 + BN 对 identity 做下采样对齐。

```python
def forward(self, x):
    identity = x
    if self.downsample is not None:
        identity = self.downsample(x)
    out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
    out = self.conv2(out); out = self.bn2(out)
    out += identity
    out = self.relu(out)
    return out
```

按 Figure 3 的格式绘制了 ResNet-34 / ResNet-50 / ResNet-101 的结构框图（报告图 5-1 ~ 5-3），并对比参数量：

| 网络 | 基本块 | 各 stage 块数 | 输出通道（stage1→4） | 参数量 |
| --- | --- | --- | --- | --- |
| ResNet-18 | BasicBlock×2 | 2, 2, 2, 2 | 64 / 128 / 256 / 512 | 11.7 M |
| ResNet-34 | BasicBlock×2 | 3, 4, 6, 3 | 64 / 128 / 256 / 512 | 21.8 M |
| ResNet-50 | Bottleneck×3 | 3, 4, 6, 3 | 256 / 512 / 1024 / 2048 | 25.6 M |
| ResNet-101 | Bottleneck×3 | 3, 4, 23, 3 | 256 / 512 / 1024 / 2048 | 44.5 M |
| AlexNet（对照） | — | — | — | 57.0 M |

**Q2：逐 epoch 日志与 AlexNet 对比**

在 `train.py` 中每个 epoch 结束后把指标写入 `results/<run_name>/train_log.csv`（字段：epoch、train_loss、train_acc、val_loss、val_acc、lr、epoch_time_s、is_best），并保存 config / summary；加入 AMP 混合精度、cosine 退火，以及 `--weights` / `--freeze` 开关（覆盖预训练微调、冻结主干、从零训练三种范式）。

| 实验 | epoch | 初始 lr | 最优 val_acc | 最优 epoch | s/epoch |
| --- | --- | --- | --- | --- | --- |
| AlexNet / 从零 | 20 | 1e-2 | 78.80% | 19 | 5.3 |
| ResNet-34 / 从零 | 3 | 1e-2 | 61.90% | 3 | 22.6 |
| ResNet-34 / 从零 | 20 | 1e-2 | 86.40% | 20 | 7.2 |
| ResNet-34 / 预训练 | 3 | 1e-3 | 93.80% | 3 | 22.9 |
| ResNet-34 / 冻结主干 | 3 | 1e-3 | 87.10% | 3 | 19.8 |
| ResNet-50 / 从零 | 20 | 1e-2 | 78.30% | 20 | 10.1 |
| ResNet-50 / 预训练 | 3 | 1e-3 | 94.20% | 3 | 32.7 |

相同数据划分和 20 epoch 预算下，ResNet-34 从零训练达到 **86.40%**，高于 AlexNet 的 78.80%；若使用 ImageNet 预训练，ResNet-34 仅需 3 个 epoch 就到 **93.80%**（首 epoch 即 91.70%）。ResNet-34 参数量约为 AlexNet 的 1/3，精度却更高。分类别看，ResNet 宏平均 F1 为 0.939，AlexNet 为 0.788。

**Q3：预训练权重 vs 从零训练**

| epoch | 从零训练 val_acc | 预训练微调 val_acc | 差距 |
| --- | --- | --- | --- |
| 1 | 44.70% | 91.70% | +47.00 pp |
| 2 | 52.40% | 93.60% | +41.20 pp |
| 3 | 61.90% | 93.80% | +31.90 pp |

预训练权重把 ImageNet 学到的通用视觉特征作为先验注入，不仅收敛更快、最终精度更高，还能缓解小数据集上的过拟合；仅冻结主干训练分类头（2.5 K 参数）即可达到 87.10%。从零训练的 ResNet-50（78.30%）甚至低于更浅的 ResNet-34（86.40%），体现了深层网络的优化困难，而预训练权重绕过了该问题。

**MNIST 上的 ResNet 从零训练**

| 网络 | epoch | 最优 val_acc |
| --- | --- | --- |
| LeNet / 从零 | 10 | 98.99% |
| AlexNet / 从零 | 10 | 99.68% |
| ResNet-18 / 从零 | 10 | 99.66% |
| ResNet-34 / 从零 | 10 | 99.70% |
| ResNet-18 / 预训练 | 3 | 99.47% |

MNIST 任务简单，深度带来的收益有限；预训练与从零训练差距仅 0.19 个百分点，说明迁移学习的收益取决于源域与目标域的相似程度。

**拓展工作**：探讨了扩大到 Oxford 102 Flowers 等更多类别数据集的微调方案，以及手机拍照识别的完整链路与注意事项（构图尺度、域偏移微调、置信度阈值、TorchScript/ONNX 导出与端侧部署）。

### 实验四：RNN Applications — SimpleRNN

**数据**：自生成 1 ksps、4 s 的周期性音频信号（4000 点），由三个正弦分量叠加：

```
y(n) = 1.0·sin(2π·10t) + 0.3·sin(2π·20t + 100) + 0.1·sin(2π·24t + 200)
```

采样连续 2000 点作训练段、剩余中取连续 250 点作测试段，以长度 L=50 的滑动窗口构造样本（训练集 1950 个窗口、测试集 200 个）。

**模型与基线**：SimpleRNN（输入 1 维、隐层 64 维、共 4353 参数）+ 线性输出层；MSE 损失、SGD（momentum=0.9，lr=0.01），batch 64，训练 200 epoch 并导出权重。测试集指标：

- **RMSE = 0.00559，MAE = 0.00489，R² = 0.999944，最大绝对误差 0.01033**；预测曲线与真值几乎完全重合。

**损失函数对比**（Adam，各取最优 lr=1e-3）：

| 损失函数 | RMSE | MAE | R² | 最大绝对误差 |
| --- | --- | --- | --- | --- |
| MSE | 0.00238 | 0.00196 | 0.999990 | 0.00523 |
| L1 | 0.00582 | 0.00543 | 0.999940 | 0.01154 |
| Huber | 0.00232 | 0.00189 | 0.999990 | 0.00519 |
| LogCosh | 0.00218 | 0.00177 | 0.999992 | 0.00462 |

MSE / Huber / LogCosh 精度接近，L1 因误差极小时梯度恒定而难以精细收敛；学习率对结果的影响大于损失函数的选择（lr 升到 3e-3 / 1e-2 后训练变得不稳定）。

**优化器对比**（MSE，200 epoch）：

| 优化器 | lr | RMSE | MAE | R² | 最大绝对误差 |
| --- | --- | --- | --- | --- | --- |
| SGD | 1e-2 | 0.01258 | 0.01090 | 0.999718 | 0.02439 |
| SGD + Momentum(0.9) | 1e-2 | 0.00559 | 0.00489 | 0.999944 | 0.01033 |
| RMSprop | 1e-3 | 0.02368 | 0.01991 | 0.999001 | 0.05089 |
| Adam | 3e-3 | 0.00303 | 0.00254 | 0.999984 | 0.00598 |
| AdamW | 3e-3 | 0.04171 | 0.03230 | 0.996900 | 0.10636 |

Adam 综合表现最好（lr=1e-3 时 RMSE 可降至 0.00238）；纯 SGD 收敛慢，动量显著改善；AdamW 的默认权重衰减对该小模型有害。

**拓展：LSTM 与 GRU**（MSE + Adam，lr=3e-3，200 epoch）

| 循环单元 | 参数量 | RMSE | MAE | R² | 最大绝对误差 |
| --- | --- | --- | --- | --- | --- |
| SimpleRNN | 4,353 | 0.00303 | 0.00254 | 0.999984 | 0.00598 |
| LSTM | 17,217 | 0.00217 | 0.00169 | 0.999992 | 0.00481 |
| GRU | 12,929 | 0.00498 | 0.00425 | 0.999956 | 0.00982 |

对这段短而确定的周期信号，SimpleRNN 已足够；LSTM 以约 4 倍参数量换来约 28% 的 RMSE 下降，门控结构对训练不稳定性的鲁棒性略好。

**复现说明**：各实验的完整实现、训练命令、结果表格与图表记录在对应 PDF 报告的附录 A（复现步骤）与附录 B（实验产物清单）中。实验三原始工程目录 `project/exp3_resnet/`（`split.py`、`model.py`、`train.py`、`predict.py`、`evaluate.py`、`diagrams.py`、`analyze.py`），实验四原始工程目录 `project/exp4_rnn/`（`data.py`、`model.py`、`train.py`、`run_experiments.py`）。实验四全部 21 组训练配置在 RTX 5070 上约 170 s 完成，随机种子固定为 42，结果可复现。

---

## 二、学术讲座听讲报告

### 1. 数控机床刀具磨损在线监测方法与应用

| 项目 | 信息 |
| --- | --- |
| 主讲人 | 刘泽鹏 |
| 时间 | 2026 年 12 月 8 日（周二）14:30—15:30 |
| 地点 | 安楼 A206 |
| 报告文件 | `report/1.pdf` |

**讲座要点**：围绕“复杂动态加工过程中如何实时、准确、定量地判断刀具磨损状态”这一核心问题，介绍数字孪生驱动的刀具磨损在线监测方法。技术链条为：以主轴与夹具两路振动信号建立 NARX 多项式模型，用正交最小二乘与局部正则化辨识模型结构，再借助 GALES 分解得到非线性输出频率响应函数（NOFRFs），构成模型频率特征（MFFs）；按加工特征划分六个子分类模型，由 SVM 输出健康判别，经滑动平均得到状态指标 SI，再由训练集 SI 多项式拟合确定预测阈值 Tp，在线阶段 SI 持续超过 Tp 即判为磨损。

**实验与结论**：实验在英国谢菲尔德大学 AMRC 的 DMU 40 evo 五轴加工中心上完成，两把四刃硬质合金立铣刀加工 Ti-6Al-4V，主轴转速 2586.27 r/min、进给速度 1055.20 mm/min、切宽 2 mm、切深 20 mm，磨损量由约 150 微米增长到 400 微米，单把刀提取 2160 个 MFFs。六个子分类模型 AUC 在 0.78—0.88 之间；以 280 微米为磨损阈值，离线训练预测误差 11.05 微米、在线监测误差 5.73 微米，均在预设 20 微米误差阈值之内；传统信号特征法在真实磨损 183.34 微米时即提前报警，误差达 96.66 微米。单次特征计算耗时 5—8 s，监测周期设为 10 s。

**个人思考**：① 模型频率特征来自刀具—工件系统的物理响应，是其在变工况下比信号统计特征稳定的原因；② 工程落地依赖阈值拟合、连续超限判定、监测周期与算法耗时匹配等细节；③ 数字孪生的“实时”可以量化为采样率、传输延迟与更新周期。

### 2. Augmented Intelligence for Human-in-the-Loop Interactive Systems

| 项目 | 信息 |
| --- | --- |
| 主讲人 | 钱靖（同济大学电子与信息工程学院 副教授） |
| 时间 | 2026 年 12 月 14 日（周一）11:00—12:00 |
| 地点 | 安楼 204 |
| 报告文件 | `report/2.pdf` |

**讲座要点**：以“人在回路中的增强智能”为主题，讨论如何让 AI 补足而非替代人的能力——既理解用户与环境，又以自适应界面支持自然交互。介绍了四项工作：Portal-ble（UIST 2019）用手机背部红外传感器实现无头显的手部抓取与虚拟操作，并提出“容差”式设计与高亮、振动等多模态反馈；自由手势输入的个性化（CHI EA 2020）通过多通道反馈与自适应参数提升操作速度与准确性、降低认知负荷；Dually Noted（CHI 2022）用手机 AR 将注释附着到打印文档的版面位置；以及双摄像头手机 AR 交互设计空间（2025）。

**方法与验证**：各研究按“构建系统—观察用户—迭代设计—用户实验”的路径推进，以任务速度、成功率、满意度与认知负荷为指标。Portal-ble 的实验显示，加入容差机制与多模态反馈后任务显著更快、更成功、更令人满意；其中振动反馈作用在握持手机的手而非抓取的手，仍有助操作成功。

**个人思考**：增强而非替代——人保留控制与判断，系统宽容对待“不完美”的操作；研究应从“用户为什么会失败”出发定义问题，再用实验检验设计；系统不能只停在“代码能跑通”，开源与真实部署能带来真实反馈。

### 3. 具身多媒体计算

| 项目 | 信息 |
| --- | --- |
| 主讲人 | 刘洋（同济大学电子与信息工程学院 助理教授，EPIC Lab 负责人） |
| 时间 | 2026 年 12 月 21 日（周一）11:00—12:00 |
| 地点 | 安楼 A204 |
| 报告文件 | `report/3.pdf`（提交副本 `report/2354172宋睿轩.pdf`） |

**讲座要点**：传统多媒体围绕“给人看”设计（人类视觉阈值压缩、PSNR/SSIM 评价），与具身智能体“感知—决策—行动”闭环的需求存在结构性错位，讲座由此提出具身多媒体（Embodied Multimedia）这一交叉研究范式——它是支撑具身智能的多模态数据与通信基础设施。内容分三部分：① 问题提出，对比传统多媒体与具身多媒体在数据采集、通信、检索、生成与评价五个维度的差异（目标由“人类观察者”变为“具身智能体”，核心由“感知保真”变为“任务执行”）；② 数据—通信—认知—评价四层统一架构及关键技术——主动多模态感知（事件相机、触觉/视触觉）、语义引导修复、语义保持的神经压缩、语义通信与端—边—云协同、智能体检索、世界模型（DreamerV3、V-JEPA 2）、视觉语言导航与 VLA 模型（RT-1/RT-2、π0、FAST），以及“机器偏好”图像质量评价（CVPR 2025，225 万样本）、认知/动作基准；③ 四层对应的挑战（时间对齐、网络不可靠、sim-to-real、端侧算力）与五大前沿方向（语义通信、物理智能、具身异常感知、元宇宙交互、艺术创作）。

**相关文献**：团队综述 *Embodied Multimedia: A Tutorial*（arXiv:2609.04204, 2026）、CRCL（IEEE TIP 2025）、Grasp Transformer（IEEE TIE 2025）等。

**个人思考**：评价标准决定研究方向——传统指标衡量“像不像”，具身场景关心“能不能用”；四层架构说明瓶颈往往不在单点算法，而在压缩、时延与资源约束的系统协同；触觉与事件相机等真实物理数据不可替代。

---

## 三、论文讲解：DriveMoE

| 项目 | 信息 |
| --- | --- |
| 论文 | DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving（Zhenjie Yang 等，CVPR 2026） |
| 汇报文件 | `report/DriveMoE.pptx`（23 页） |
| 原文 | `paper/08.pdf` |

**汇报结构**：Introduction / Method / Experiments / Conclusion / Demo。

**方法**：基于 Drive-π0 的视觉-语言-动作框架（PaliGemma 视觉语言骨干 + Flow Matching 条件动作模型，输出 H 个二维航点，再经 PID 转为转向、油门、制动），论文引入两处条件计算（MoE）：

- **Vision MoE**：借鉴驾驶员选择性观察，固定当前与前一帧前视图，按场景与导航目标由 Router 动态补充一个摄像头视角（Top-K 选择），训练时用轨迹/目标框/地图构造的视角标签监督；
- **Action MoE**：借鉴驾驶员技能切换，由共享专家与技能专家组成，Router 选择 Top-K 专家；比较 token 级路由与轨迹级（平均摘要用于路由）两种粒度，路由监督（技能标签分类损失）与流匹配回归损失联合优化；
- **两阶段训练**：阶段一用 GT 视角/技能标签建立分工，阶段二用 Router 预测路由继续联合优化，缩小标签指导与实际推理的差异。

**主要实验结果**（CARLA / Bench2Drive，220 条挑战路线，950 训练 + 50 验证，3 次运行平均）：

| 指标 | Drive-π0（基线） | DriveMoE |
| --- | --- | --- |
| DS（ Driving Score） | 55.85 | **74.22**（+32.9%） |
| SR（Success Rate） | 30.00% | **48.64%**（+18.64 pp） |

- 五项能力评测（并道、超车、急刹、让行、交通标志）均值由 33.37 提升至 47.91；交通标志 +20.49 pp、急刹 +20.45 pp 增益最突出；
- 视觉消融：动态视角 + 视角监督的 DS 为 74.22（260 ms），高于全视角的 62.27（700 ms）；无监督动态选择为 69.71；
- 动作消融：轨迹级路由 73.88 vs token 级 65.62；Router 准确率 Vision 88.85%、Action 65.40%；
- 模块消融：去掉 Vision MoE 或 Action MoE 后 DS 分别降至 68.68 与 67.31，完整模型为 74.22。

**结论与开放问题**：Vision MoE 与 Action MoE 分别改变“看哪里”的输入预算与“谁来算”的计算分工，在当前基准上共同支撑完整模型的收益；但路由错误的传递、稀有技能的覆盖、闭环得分与舒适性的权衡，仍需进一步研究。

---

## 四、课程相关参考文献（`paper/`，共 21 篇）

| 编号 | 论文 |
| --- | --- |
| 01 | π0: A Vision-Language-Action Flow Model for General Robot Control |
| 02 | VGGT: Visual Geometry Grounded Transformer |
| 03 | π³: Permutation-Equivariant Visual Geometry Learning（ICLR 2026） |
| 04 | Weather-Conditioned Depth Anything |
| 05 | Motus: A Unified Latent Action World Model |
| 06 | Stereo World Model: Camera-Guided Stereo Video Generation |
| 07 | StereoWorld: Geometry-Aware Monocular-to-Stereo Video Generation |
| 08 | **DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving**（讲解论文） |
| 09 | GeoWorld: Geometric World Models |
| 10 | DreamStereo: Towards Real-Time Stereo Inpainting for HD Videos |
| 11 | OpenVO: Open-World Visual Odometry with Temporal Dynamics Awareness |
| 12 | X-AVDT: Audio-Visual Cross-Attention for Robust Deepfake Detection |
| 13 | LiteSense: Lifting Lightweight ToF with RGB for High-Resolution Metric Depth Estimation |
| 14 | Dr.Occ: Depth- and Region-Guided 3D Occupancy from Surround-View Cameras for Autonomous Driving |
| 15 | VAD-GS: Visibility-Aware Densification for 3D Gaussian Splatting in Dynamic Urban Scenes |
| 16 | PanoVGGT: Feed-Forward 3D Reconstruction from Panoramic Imagery |
| 17 | X-Stream: Exploring MLLMs as Multiplexers for Multi-Stream Understanding |
| 18 | OmniVGGT: Omni-Modality Driven Visual Geometry Grounded Transformer |
| 19 | QVGGT: Post-Training Quantized Visual Geometry Grounded Transformer |
| 20 | ArtHOI: Taming Foundation Models for Monocular 4D Reconstruction of Hand-Articulated-Object Interactions |
| 21 | Bootstrap Your Own AV-Proxies: Adaptive Contrastive and Prototype Learning for Audio-Visual Segmentation |

## 参考论文

1. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*. CVPR 2016. <https://arxiv.org/abs/1512.03385>
2. Krizhevsky A, Sutskever I, Hinton G. *ImageNet Classification with Deep Convolutional Neural Networks*. NIPS 2012.
3. Yosinski J, Clune J, Bengio Y, Lipson H. *How transferable are features in deep neural networks?* NIPS 2014. <https://arxiv.org/abs/1411.1792>
4. Ioffe S, Szegedy C. *Batch Normalization*. ICML 2015.
5. He K, Zhang X, Ren S, Sun J. *Identity Mappings in Deep Residual Networks*. ECCV 2016.
6. LeCun Y, Bottou L, Bengio Y, Haffner P. *Gradient-based learning applied to document recognition*. Proceedings of the IEEE, 1998.
7. Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014.
