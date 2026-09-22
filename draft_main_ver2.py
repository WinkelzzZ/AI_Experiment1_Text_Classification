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

# --- 在这里开始你的实验！ ---
# 现在，你可以使用 X_train, y_train, 和 X_test_unlabeled 这三个变量
# 来进行后续的特征提取、模型训练和预测了。

from sklearn.model_selection import train_test_split

#把原本的 X_train 和 y_train 拆开，80%留给训练，20%拿来做验证
X_train, X_val, y_train, y_val = train_test_split(
    X_train, 
    y_train, 
    test_size=0.2, 
    random_state=42,  #固定随机种子，保证每次运行划分结果一样
    stratify=y_train  #保证分出来的验证集里，各个类别的比例跟原数据一致
)
print(f"\n【验证集划分完毕】最终训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}\n")

# --- 开始探索与实验 ---

# 1. 创建更强大的 TF-IDF 向量化器
from sklearn.feature_extraction.text import TfidfVectorizer
#加入 stop_words='english' 自动去除英文中的常见无意义词（如 the, is, in 等）
print("\n进行特征提取 (TF-IDF)：")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english') 
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val) #验证集只做 transform，防止数据泄露
X_test_tfidf = vectorizer.transform(X_test_unlabeled) #测试集同样

from sklearn.metrics import accuracy_score

#模型一：支持向量机 (SVM)

from sklearn.svm import SVC
print("\n开始训练支持向量机 (SVM) 模型")
#根据提示，使用线性核 (kernel='linear') 
svm_model = SVC(kernel='linear', C=1.0, random_state=42)
svm_model.fit(X_train_tfidf, y_train)

#验证并输出分数
svm_val_pred = svm_model.predict(X_val_tfidf)
svm_accuracy = accuracy_score(y_val, svm_val_pred)
print(f"SVM 验证集准确率: {svm_accuracy:.4f}")

#模型二：逻辑回归 (Logistic Regression)

from sklearn.linear_model import LogisticRegression
print("\n 开始训练逻辑回归 (LR) 模型 ")
#加入max_iter=1000 固定随机数种子
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)

#验证并输出分数
lr_val_pred = lr_model.predict(X_val_tfidf)
lr_accuracy = accuracy_score(y_val, lr_val_pred)
print(f"逻辑回归 验证集准确率: {lr_accuracy:.4f}")

#将表现更好的模型的预测结果保存下来
print("\n生成最终预测并保存到 predictions.csv……")
#预测毫无疑问要用最好的模型（这里你等会看一下谁分高，我就先默认保存 SVM 的结果）
final_predictions = svm_model.predict(X_test_tfidf)

import pandas as pd
pd.DataFrame(final_predictions).to_csv('predictions.csv', index=False, header=False)

#损失函数曲线绘制
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

print("\n训练 MLP 模型以生成损失函数图表")
#训练一个多层感知机模型
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=50, random_state=42)
mlp_model.fit(X_train_tfidf, y_train)

#提取 MLP 记录的每一步的 loss
loss_values = mlp_model.loss_curve_

#开始画图
plt.figure(figsize=(8, 5))
plt.plot(loss_values, label='Training Loss', color='blue', linewidth=2, marker='o', markersize=4)
plt.title("Training Loss Curve (MLP)")  #图表标题
plt.xlabel("Iterations (Epochs)")       #X轴：迭代次数
plt.ylabel("Loss")                      #Y轴：损失值
plt.legend()
plt.grid(True)

#保存图片到当前文件夹
plt.savefig("loss_curve.png", dpi=300) 
print("损失函数图表已保存为 loss_curve.png")

#显示图表
plt.show() 
# =======================================================================
