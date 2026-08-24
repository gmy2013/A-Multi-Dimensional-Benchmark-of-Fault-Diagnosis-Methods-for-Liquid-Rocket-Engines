"""
小样本学习实验主脚本 - 修复版
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_loader import load_all_data, preprocess_data
from data_loader_few_shot import (
    prepare_few_shot_train_test_simple,
    augment_time_series,
    prepare_episodic_data
)
from models_few_shot import get_few_shot_model
from train_few_shot import (
    train_few_shot_deep,
    train_few_shot_ml,
    evaluate_few_shot
)
from utils import save_results


def run_few_shot_experiment():
    """
    运行小样本学习实验
    """
    print("\n" + "="*60)
    print("实验4: 小样本学习实验")
    print("="*60)

    # ==================== 加载数据 ====================
    all_data, all_labels, all_units = load_all_data(BASE_PATH)

    if len(all_data) == 0:
        print("错误: 没有加载到任何数据！")
        return {}

    # 预处理
    X_full, y_full = preprocess_data(all_data, all_labels, use_steady=False)
    print(f"完整数据集: {X_full.shape}")

    # 用于SVM的稳态数据
    X_steady, y_steady = preprocess_data(all_data, all_labels, use_steady=True)

    # ==================== 实验设置 ====================
    # 测试不同shot数
    shots = [1, 2, 3, 5, 10, 20]

    # 待测试的方法
    methods = {
        'LSTM': 'deep',
        'SVM': 'ml',
    }

    all_results = {}

    # ==================== 实验1: 标准小样本 ====================
    print("\n" + "-"*50)
    print("实验4.1: 标准小样本学习")
    print("-"*50)

    results_standard = {}

    for n_shot in shots:
        print(f"\n>>> N-shot = {n_shot}")

        try:
            # 使用简化版数据准备
            support_X, support_y, val_X, val_y, test_X, test_y = prepare_few_shot_train_test_simple(
                X_full, y_full, n_shot, test_size=0.3, random_state=SEED
            )

            print(f"  支持集: {len(support_X)} 样本, 测试集: {len(test_X)} 样本")

            # 数据增强 (仅对少数样本)
            if n_shot <= 5 and len(support_X) > 0:
                support_X_aug = augment_time_series(support_X, augmentation_type='all')
                support_y_aug = np.repeat(support_y, 5)
                print(f"  数据增强: {len(support_X)} -> {len(support_X_aug)}")
            else:
                support_X_aug = support_X
                support_y_aug = support_y

            results_shot = {}

            for method_name, method_type in methods.items():
                print(f"  训练: {method_name}")

                try:
                    if method_type == 'deep':
                        # 深度学习模型
                        input_shape = (X_full.shape[1], X_full.shape[2])
                        model = get_few_shot_model(method_name, input_shape, NUM_CLASSES)

                        # 检查是否有足够的样本
                        if len(support_X_aug) < 2:
                            print(f"    警告: 样本太少，跳过")
                            results_shot[method_name] = {'accuracy': 0, 'train_time': 0}
                            continue

                        model, history, train_time = train_few_shot_deep(
                            model, support_X_aug, support_y_aug,
                            val_X, val_y, NUM_CLASSES,
                            epochs=30, verbose=0
                        )
                        accuracy = evaluate_few_shot(model, method_name, test_X, test_y)

                    else:
                        # 传统机器学习 (使用稳态值)
                        if len(support_X) < 2:
                            print(f"    警告: 样本太少，跳过")
                            results_shot[method_name] = {'accuracy': 0, 'train_time': 0}
                            continue

                        support_X_steady, _ = preprocess_data(support_X, support_y, use_steady=True)
                        test_X_steady, _ = preprocess_data(test_X, test_y, use_steady=True)
                        model = get_few_shot_model(method_name, None, NUM_CLASSES)
                        model, train_time = train_few_shot_ml(model, support_X_steady, support_y, verbose=0)
                        accuracy = evaluate_few_shot(model, method_name, test_X_steady, test_y)

                    results_shot[method_name] = {
                        'accuracy': accuracy,
                        'train_time': train_time,
                        'n_shot': n_shot
                    }
                    print(f"    准确率: {accuracy*100:.2f}%")

                except Exception as e:
                    print(f"    错误: {e}")
                    results_shot[method_name] = {'accuracy': 0, 'train_time': 0, 'n_shot': n_shot}

            results_standard[n_shot] = results_shot

        except Exception as e:
            print(f"  错误: 数据准备失败 - {e}")
            results_standard[n_shot] = {}

    all_results['standard'] = results_standard

    # ==================== 结果可视化 ====================
    print("\n" + "-"*50)
    print("生成结果图表")
    print("-"*50)

    # 图1: 小样本学习曲线
    if results_standard:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 各方法准确率 vs N-shot
        ax = axes[0]
        for method_name in methods.keys():
            accuracies = []
            valid_shots = []
            for n_shot in shots:
                if n_shot in results_standard and method_name in results_standard[n_shot]:
                    acc = results_standard[n_shot][method_name]['accuracy'] * 100
                    accuracies.append(acc)
                    valid_shots.append(n_shot)
            if accuracies:
                ax.plot(valid_shots, accuracies, marker='o', label=method_name, linewidth=2)

        ax.set_xlabel('Number of Shots per Class (N)', fontsize=12)
        ax.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax.set_title('Few-Shot Learning Performance', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 训练时间 vs N-shot
        ax = axes[1]
        for method_name in methods.keys():
            times = []
            valid_shots = []
            for n_shot in shots:
                if n_shot in results_standard and method_name in results_standard[n_shot]:
                    t = results_standard[n_shot][method_name]['train_time']
                    times.append(t)
                    valid_shots.append(n_shot)
            if times:
                ax.plot(valid_shots, times, marker='s', label=method_name, linewidth=2)

        ax.set_xlabel('Number of Shots per Class (N)', fontsize=12)
        ax.set_ylabel('Training Time (s)', fontsize=12)
        ax.set_title('Training Time vs N-shot', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{RESULT_DIR}/few_shot_learning_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    # ==================== 打印汇总表格 ====================
    print("\n" + "="*60)
    print("小样本学习实验 - 结果汇总")
    print("="*60)

    if results_standard:
        print(f"\n{'N-shot':<10}", end='')
        for method_name in methods.keys():
            print(f"{method_name:<12}", end='')
        print()
        print("-"*60)

        for n_shot in shots:
            print(f"{n_shot:<10}", end='')
            for method_name in methods.keys():
                if n_shot in results_standard and method_name in results_standard[n_shot]:
                    acc = results_standard[n_shot][method_name]['accuracy'] * 100
                    print(f"{acc:>6.2f}%     ", end='')
                else:
                    print(f"{'N/A':<10}", end='')
            print()
    else:
        print("没有有效的小样本实验结果")

    print("="*60)

    # 保存结果
    save_results(all_results, 'few_shot_experiments')

    return all_results


if __name__ == "__main__":
    results = run_few_shot_experiment()