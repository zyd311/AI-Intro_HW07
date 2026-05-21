# 基础工具
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 数据划分与评估
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# 深度学习工具（TensorFlow/Keras）
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

# 忽略警告，让界面干净点
import warnings
warnings.filterwarnings('ignore')

# ------------------- 这里只需要改这一行！！！ -------------------
# 改成你自己的数据集路径
root_path = r"D:\hw07\chest_xray"
# -------------------------------------------------------------

# 各子文件夹路径
train_dir = os.path.join(root_path, 'train')
test_dir = os.path.join(root_path, 'test')
val_dir = os.path.join(root_path, 'val')

# 统计每个文件夹里的正常/肺炎图片数量
def count_images(dir_path):
    normal = len(os.listdir(os.path.join(dir_path, 'NORMAL')))
    pneumonia = len(os.listdir(os.path.join(dir_path, 'PNEUMONIA')))
    return normal, pneumonia

train_normal, train_pneumonia = count_images(train_dir)
test_normal, test_pneumonia = count_images(test_dir)
val_normal, val_pneumonia = count_images(val_dir)

print(f"训练集：正常 = {train_normal} 张，肺炎 = {train_pneumonia} 张，合计 {train_normal+train_pneumonia} 张")
print(f"测试集：正常 = {test_normal} 张，肺炎 = {test_pneumonia} 张，合计 {test_normal+test_pneumonia} 张")
print(f"原始验证集：正常 = {val_normal} 张，肺炎 = {val_pneumonia} 张，合计 {val_normal+val_pneumonia} 张")

# 数据预处理 + 按8:2划分训练/验证集
img_size = 224
batch_size = 32

# 训练集：数据增强（防止过拟合）+ 划分20%做验证集
train_datagen = ImageDataGenerator(
    rescale=1./255,  # 把像素值从0-255缩到0-1，加快训练
    rotation_range=15,  # 随机旋转±15度
    width_shift_range=0.1,  # 随机水平平移
    height_shift_range=0.1, # 随机垂直平移
    horizontal_flip=True,  # 随机水平翻转
    validation_split=0.2   # 关键：从训练集里划分20%作为验证集
)

# 测试集：只做归一化，不做增强
test_datagen = ImageDataGenerator(rescale=1./255)

# 生成训练集（用划分的80%数据）
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary',  # 二分类问题，标签是0/1
    subset='training',
    shuffle=True  # 打乱数据顺序，防止模型记顺序
)

# 生成验证集（用划分的20%数据，从训练集来的）
val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    shuffle=True
)

# 生成测试集（用原始的test文件夹数据，不参与训练）
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False  # 测试集不要打乱，方便后续评估
)

# 打印一下类别对应的标签（0是正常，1是肺炎）
print("类别与标签对应关系:", train_generator.class_indices)

# 构建简单CNN模型（作业方案A，推荐入门）
model = Sequential([
    # 第1个卷积块
    Conv2D(32, (3,3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D((2,2)),
    BatchNormalization(),  # 批量归一化，稳定训练
    
    # 第2个卷积块
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    BatchNormalization(),
    
    # 第3个卷积块
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    BatchNormalization(),
    
    # 第4个卷积块
    Conv2D(256, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    BatchNormalization(),
    
    # 展平层，把二维特征变成一维向量
    Flatten(),
    
    # 全连接层 + Dropout防止过拟合
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # 二分类输出层，sigmoid输出0-1概率
])

# 编译模型：设置损失函数、优化器和评估指标
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',  # 二分类专用损失函数
    metrics=['accuracy']  # 训练时监控准确率
)

# 打印模型结构，方便你写报告
model.summary()

# 训练模型，记录训练过程（loss和accuracy变化）
print("开始训练模型...")
history = model.fit(
    train_generator,
    epochs=15,  # 先设15轮，不够再调，一般10-20轮就够了
    validation_data=val_generator,
    verbose=1
)

# 创建保存图片的文件夹（作业要求figures目录）
os.makedirs('figures', exist_ok=True)

# 画训练/验证的Loss曲线
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# 画训练/验证的Accuracy曲线
plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('figures/training_curves.png', dpi=300)  # 保存图片，作业要用
plt.show()

# 在测试集上评估模型，计算所有指标
print("开始在测试集上评估模型...")
test_steps = test_generator.samples // test_generator.batch_size + 1
y_pred_proba = model.predict(test_generator, steps=test_steps)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()  # 概率>0.5就判为肺炎（1）
y_true = test_generator.classes  # 真实标签

# 计算四个核心指标
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("===== 测试集评估指标 =====")
print(f"准确率 (Accuracy): {acc:.4f}")
print(f"精确率 (Precision): {precision:.4f}")
print(f"召回率 (Recall): {recall:.4f}")
print(f"F1分数 (F1-Score): {f1:.4f}")

# 画混淆矩阵
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Pneumonia'],
            yticklabels=['Normal', 'Pneumonia'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.savefig('figures/confusion_matrix.png', dpi=300)
plt.show()

# 保存训练好的模型，方便复现
model.save('pneumonia_cnn_model.h5')
print("模型已保存为 pneumonia_cnn_model.h5")