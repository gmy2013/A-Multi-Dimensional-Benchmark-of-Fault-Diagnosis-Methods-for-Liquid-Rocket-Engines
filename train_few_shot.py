"""
小样本学习训练模块 - 修复版
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score
import time
from config import SEED, BATCH_SIZE, PATIENCE


def train_few_shot_deep(model, X_train, y_train, X_val, y_val,
                        num_classes, epochs=50, verbose=0):
    """
    训练小样本深度学习模型
    """
    # 检查数据是否为空
    if len(X_train) == 0:
        print("  警告: 训练集为空")
        return model, None, 0

    # 检查类别数
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        print(f"  警告: 训练集只有 {len(unique_classes)} 个类别")
        # 使用较低的学习率
        lr = 0.0005
    else:
        lr = 0.001

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy' if len(X_val) > 0 else 'accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=0
        )
    ]

    # 如果有验证集，使用验证集
    if len(X_val) > 0:
        validation_data = (X_val, y_val)
    else:
        validation_data = None

    start_time = time.time()

    try:
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=min(BATCH_SIZE, max(1, len(X_train) // 2)),
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
    except Exception as e:
        print(f"  训练失败: {e}")
        return model, None, time.time() - start_time

    train_time = time.time() - start_time
    return model, history, train_time


def train_few_shot_ml(model, X_train, y_train, verbose=0):
    """
    训练小样本传统机器学习模型
    """
    if len(X_train) == 0:
        print("  警告: 训练集为空")
        return model, 0

    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    return model, train_time


def evaluate_few_shot(model, method, X_test, y_test):
    """
    评估小样本模型
    """
    if len(X_test) == 0:
        print("  警告: 测试集为空")
        return 0.0

    try:
        if method in ['SVM', 'RF', 'KNN']:
            y_pred = model.predict(X_test)
        else:
            y_pred = model.predict(X_test)
            if len(y_pred.shape) > 1:
                y_pred = np.argmax(y_pred, axis=1)

        accuracy = accuracy_score(y_test, y_pred)
        return accuracy
    except Exception as e:
        print(f"  评估失败: {e}")
        return 0.0