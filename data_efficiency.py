"""
数据效率实验：不同训练数据量下的模型性能 - 修复版
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from config import *
from data_loader import load_all_data, preprocess_data
from train_eval import run_experiment
from utils import plot_data_efficiency, save_results


def run_data_efficiency_experiments():
    """
    运行数据效率实验
    """
    print("\n" + "="*60)
    print("实验3: 数据效率实验")
    print("="*60)

    # 加载数据
    all_data, all_labels, all_units = load_all_data(BASE_PATH)

    if len(all_data) == 0:
        print("错误: 没有加载到任何数据，请检查路径！")
        return {}

    # 准备完整数据集
    X_full, y_full = preprocess_data(all_data, all_labels, use_steady=False)

    if len(X_full) == 0:
        print("错误: 数据预处理失败！")
        return {}

    print(f"完整数据集: {X_full.shape}")

    # 划分完整训练集和测试集
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_full, y_full, test_size=TEST_SIZE, random_state=SEED, stratify=y_full
    )

    # 检查训练集每个类别的样本数
    from collections import Counter
    class_counts = Counter(y_train_full)
    min_count = min(class_counts.values())
    print(f"训练集每个类别最少样本数: {min_count}")

    # 选择的模型（减少模型数量，加快实验）
    models_to_test = ['LSTM', 'SVM']

    all_results = {}

    for ratio in DATA_EFFICIENCY_RATIOS:
        print(f"\n{'='*50}")
        print(f"训练数据比例: {ratio*100:.0f}%")
        print(f"{'='*50}")

        # 从完整训练集采样子集
        n_samples = int(len(X_train_full) * ratio)

        # 确保每个类别至少有2个样本（用于分层划分）
        if min_count * ratio < 2:
            print(f"警告: 比例 {ratio*100:.0f}% 下某些类别样本不足，使用非分层划分")
            # 随机采样
            indices = np.random.choice(len(X_train_full), n_samples, replace=False)
            X_train_sub = X_train_full[indices]
            y_train_sub = y_train_full[indices]
            # 非分层划分
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_sub, y_train_sub, test_size=VAL_SIZE, random_state=SEED
            )
        else:
            # 分层采样
            try:
                X_train_sub, _, y_train_sub, _ = train_test_split(
                    X_train_full, y_train_full,
                    train_size=n_samples,
                    random_state=SEED,
                    stratify=y_train_full
                )
                # 分层划分验证集
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train_sub, y_train_sub,
                    test_size=VAL_SIZE,
                    random_state=SEED,
                    stratify=y_train_sub
                )
            except ValueError:
                print(f"警告: 比例 {ratio*100:.0f}% 下分层划分失败，使用非分层划分")
                indices = np.random.choice(len(X_train_full), n_samples, replace=False)
                X_train_sub = X_train_full[indices]
                y_train_sub = y_train_full[indices]
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train_sub, y_train_sub,
                    test_size=VAL_SIZE,
                    random_state=SEED
                )

        print(f"训练集: {X_train.shape[0]} 样本, 验证集: {X_val.shape[0]} 样本")
        print(f"训练集类别分布: {np.unique(y_train, return_counts=True)}")

        results = {}
        input_shape = (X_train.shape[1], X_train.shape[2])

        for model_name in models_to_test:
            try:
                if model_name in ['SVM', 'RF', 'KNN']:
                    # 对SVM使用稳态值
                    X_train_steady, _ = preprocess_data(X_train, y_train, use_steady=True)
                    X_val_steady, _ = preprocess_data(X_val, y_val, use_steady=True)
                    X_test_steady, _ = preprocess_data(X_test, y_test, use_steady=True)

                    result = run_experiment(
                        model_name, X_train_steady, X_val_steady, X_test_steady,
                        y_train, y_val, y_test,
                        X_train_steady.shape[1], NUM_CLASSES
                    )
                else:
                    result = run_experiment(
                        model_name, X_train, X_val, X_test,
                        y_train, y_val, y_test,
                        input_shape, NUM_CLASSES
                    )
                results[model_name] = result
                print(f"  {model_name}: {result['accuracy']*100:.2f}%")
            except Exception as e:
                print(f"  错误: {model_name} 实验失败: {e}")

        all_results[ratio] = results

    # 保存结果
    if all_results:
        save_results(all_results, 'data_efficiency_experiments')
        plot_data_efficiency(all_results, save_path=f'{RESULT_DIR}/data_efficiency.png')
    else:
        print("没有成功的数据效率实验")

    return all_results


def run_data_efficiency_experiments_simple():
    """
    运行数据效率实验 - 简化版，只测试两个比例
    """
    print("\n" + "="*60)
    print("实验3: 数据效率实验 (简化版)")
    print("="*60)

    # 加载数据
    all_data, all_labels, all_units = load_all_data(BASE_PATH)

    if len(all_data) == 0:
        print("错误: 没有加载到任何数据，请检查路径！")
        return {}

    # 准备完整数据集
    X_full, y_full = preprocess_data(all_data, all_labels, use_steady=False)

    if len(X_full) == 0:
        print("错误: 数据预处理失败！")
        return {}

    # 划分完整训练集和测试集
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_full, y_full, test_size=TEST_SIZE, random_state=SEED, stratify=y_full
    )

    # 使用较少的数据比例
    simplified_ratios = [0.2, 0.4, 0.6, 1.0]
    models_to_test = ['LSTM']

    all_results = {}

    for ratio in simplified_ratios:
        print(f"\n训练数据比例: {ratio*100:.0f}%")

        n_samples = int(len(X_train_full) * ratio)

        # 简单随机采样
        indices = np.random.choice(len(X_train_full), n_samples, replace=False)
        X_train_sub = X_train_full[indices]
        y_train_sub = y_train_full[indices]

        # 非分层划分
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_sub, y_train_sub, test_size=VAL_SIZE, random_state=SEED
        )

        results = {}
        input_shape = (X_train.shape[1], X_train.shape[2])

        for model_name in models_to_test:
            try:
                result = run_experiment(
                    model_name, X_train, X_val, X_test,
                    y_train, y_val, y_test,
                    input_shape, NUM_CLASSES
                )
                results[model_name] = result
                print(f"  {model_name}: {result['accuracy']*100:.2f}%")
            except Exception as e:
                print(f"  错误: {model_name} 实验失败: {e}")

        all_results[ratio] = results

    return all_results


if __name__ == "__main__":
    # 默认运行简化版
    results = run_data_efficiency_experiments_simple()