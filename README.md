**当代人工智能 - 实验一：文本分类代码仓库**
本项目使用机器学习算法（SVM、逻辑回归等）完成了一个新闻文本的 10 分类任务。

为了展示完整的实验探索过程，代码分为基础版本和优化版本。

📁 文件说明
draft_main.py (基础版本)
- 实现了基础的 TF-IDF 特征提取（保留 5000 维）。
  使用默认的支持向量机（SVM）跑通了整个分类流程，作为后续优化的 Baseline。

draft_main_ver2.py (优化版本 / 最终提交版本)
- 在特征工程中加入了` stop_words='english' `过滤无意义停用词，减少数据噪声。
  加入了支持向量机（线性核 kernel='linear'）与逻辑回归（LogisticRegression）的性能对比。
  最终通过验证集对比，生成表现最好的模型的预测结果。


🛠️ 环境依赖
本地环境 Python，并安装了以下依赖库：` conda install pandas numpy scikit-learn matplotlib`

🚀 运行说明
准备数据：将 `train_data.csv` 和` test_data_unlabeled.csv` 放置在与代码同一级的目录下。
运行代码：在终端（命令行）中运行优化版代码： `python draft_main_ver2.py`
查看结果：
终端会自动打印验证集（已按 8:2 划分）上的准确率得分。
运行结束后，会在当前目录下自动生成最终预测文件 predictions.csv。
此外，代码会在最后训练一个 MLP 模型，专门用于提取并绘制损失函数下降曲线，并自动保存为 `loss_curve.png` 图片。运行结束时会弹出该图表，关闭窗口即可结束程序。

✨ 实验亮点 (核心规范)
本代码严格遵守了机器学实验的基本规范：

严防数据泄露： 在提取 TF-IDF 特征时，严格区分` fit_transform`（仅用于训练集）和` transform`（用于验证集和测试集），确保测试集的信息绝对不会参与模型的特征构建。
保证结果可复现： 数据集划分 `(train_test_split) `和所有模型初始化时，均固定了` random_state=42`。
类分布一致性： 划分验证集时使用了 `stratify=y_train `参数，保证了验证集中各类别的比例与原始训练集完全一致。
