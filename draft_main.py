# my_experiment.py

# 1. 从我们提供的帮助脚本中导入加载函数
import pandas as pd


def load_data():
    train_df = pd.read_csv('train_data.csv')
    test_df = pd.read_csv('test_data_unlabeled.csv')
    X_train = train_df['text'].astype(str).tolist()
    y_train = train_df['target'].values
    X_test_unlabeled = test_df['text'].astype(str).tolist()
    return X_train, y_train, X_test_unlabeled

# 2. 调用函数来获取数据
#    这个函数会自动读取 .csv 文件并返回你需要的所有内容
X_train, y_train, X_test_unlabeled = load_data()

# 3. (验证步骤) 检查一下数据是否加载成功
print("--- 数据加载成功 ---")
print(f"训练集样本数量: {len(X_train)}")
print(f"训练集标签数量: {len(y_train)}")
print(f"无标签测试集样本数量: {len(X_test_unlabeled)}")
print("-" * 20)

# 打印第一个训练样本和它的标签，感受一下数据
print("第一个训练样本内容:")
print(X_train[0])
print(f"\n第一个训练样本的标签: {y_train[0]}")
print("-" * 20)

# 打印第一个需要你预测的测试样本
print("第一个无标签测试样本内容:")
print(X_test_unlabeled[0])
print("\n" + "="*50)

# --- 在这里开始你的实验！ ---
# 现在，你可以使用 X_train, y_train, 和 X_test_unlabeled 这三个变量
# 来进行后续的特征提取、模型训练和预测了。

from sklearn.model_selection import train_test_split

# 我们把老师原本的 X_train 和 y_train 拆开，80%留给训练，20%拿来做验证
X_train, X_val, y_train, y_val = train_test_split(
    X_train, 
    y_train, 
    test_size=0.2, 
    random_state=42,  # 固定随机种子，保证每次运行划分结果一样
    stratify=y_train  # 保证分出来的验证集里，各个类别的比例跟原数据一致
)
print(f"\n【验证集划分完毕】最终训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}\n")

# 举例：
# 1. 创建TF-IDF向量化器
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)

# 2. 训练一个模型...
from sklearn.svm import SVC
svm_model = SVC()
svm_model.fit(X_train_tfidf, y_train)

from sklearn.metrics import accuracy_score

# 第一步：把验证集的文本也用刚才学好的 TF-IDF 规则转换成向量
# 注意：这里千万只能用 transform，不能用 fit_transform，符合老师要求的"防止数据泄露"
X_val_tfidf = vectorizer.transform(X_val)

# 第二步：让刚训练好的 SVM 模型在验证集上做预测
y_val_pred = svm_model.predict(X_val_tfidf)

# 第三步：计算并打印准确率
val_accuracy = accuracy_score(y_val, y_val_pred)
print(f"模型训练完毕")
print(f"验证集上的准确率: {val_accuracy:.4f}\n")

# 3. 对测试集进行预测...
X_test_tfidf = vectorizer.transform(X_test_unlabeled)
predictions = svm_model.predict(X_test_tfidf)

# 4. 保存你的预测结果...
import pandas as pd
pd.DataFrame(predictions).to_csv('predictions.csv', index=False, header=False)


# ==================== 【新增：绘制并保存损失函数曲线】 ====================
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

print("\n训练 MLP 模型以生成损失函数图表")
# 训练一个多层感知机模型
# 注意：第一次实验（未优化）和第二次实验（优化后），这里的输入都是当前文件里的 X_train_tfidf
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=50, random_state=42)
mlp_model.fit(X_train_tfidf, y_train)

# 提取 MLP 记录的每一步的 loss
loss_values = mlp_model.loss_curve_

# 开始画图
plt.figure(figsize=(8, 5))
plt.plot(loss_values, label='Training Loss', color='blue', linewidth=2, marker='o', markersize=4)
plt.title("Training Loss Curve (MLP)")  # 图表标题
plt.xlabel("Iterations (Epochs)")       # X轴：迭代次数
plt.ylabel("Loss")                      # Y轴：损失值
plt.legend()
plt.grid(True)

# 保存图片到当前文件夹（两个文件跑完后，记得把图片改个名字区分开）
plt.savefig("loss_curve.png", dpi=300) 
print("损失函数图表已保存为 loss_curve.png")

# 弹窗显示图表（看完后关掉弹窗，代码才会继续/结束）
plt.show() 