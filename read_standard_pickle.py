"""
读取并输出 benchmark_experiments_results.pkl 的完整结果
"""

import pickle
import numpy as np
import pandas as pd
from config import FAULT_NAMES


def load_and_print_results():
    """
    读取并打印 benchmark_experiments_results.pkl 的完整内容
    """
    print("="*80)
    print("读取 benchmark_experiments_results.pkl")
    print("="*80)

    # 加载结果
    try:
        with open('./results/standard_experiments_results.pkl', 'rb') as f:
            results = pickle.load(f)
    except FileNotFoundError:
        # 尝试其他路径
        try:
            with open('results/benchmark_experiments_results.pkl', 'rb') as f:
                results = pickle.load(f)
        except FileNotFoundError:
            print("错误: 找不到 benchmark_experiments_results.pkl 文件")
            print("请先运行 exp1_benchmark.py")
            return None

    print(f"\n成功加载 {len(results)} 个模型的结果")
    print("="*80)

    # ==================== 1. 总体准确率汇总 ====================
    print("\n" + "="*80)
    print("1. 总体性能汇总")
    print("="*80)

    summary = []
    for model_name, res in results.items():
        summary.append({
            'Model': model_name,
            'Accuracy (%)': res['accuracy'] * 100,
            'Train Time (s)': res['train_time'],
            'Data Type': 'Full-sequence' if model_name in ['LSTM', 'GRU', 'CNN', 'Transformer'] else 'Steady-state'
        })

    df = pd.DataFrame(summary).sort_values('Accuracy (%)', ascending=False)
    print(df.to_string(index=False))

    # ==================== 2. 每类故障准确率 ====================
    print("\n" + "="*80)
    print("2. 各类故障准确率 (%)")
    print("="*80)

    # 提取每类准确率
    per_class_results = {}
    for model_name, res in results.items():
        if 'per_class_accuracy' in res:
            per_class_results[model_name] = res['per_class_accuracy']
        else:
            # 如果per_class_accuracy不存在，从混淆矩阵计算
            if 'confusion_matrix' in res and 'y_test' in res:
                cm = res['confusion_matrix']
                per_class = {}
                for cls in range(len(FAULT_NAMES)):
                    mask = (res['y_test'] == cls)
                    if np.sum(mask) > 0:
                        per_class[cls] = cm[cls, cls] / np.sum(mask)
                    else:
                        per_class[cls] = 0.0
                per_class_results[model_name] = per_class

    if per_class_results:
        # 创建表格
        print(f"{'Fault Type':<12}", end='')
        for model_name in per_class_results.keys():
            print(f"{model_name:<12}", end='')
        print()
        print("-" * (12 + 12 * len(per_class_results)))

        for cls_idx, fault_name in enumerate(FAULT_NAMES):
            print(f"{fault_name:<12}", end='')
            for model_name in per_class_results.keys():
                acc = per_class_results[model_name].get(cls_idx, 0) * 100
                print(f"{acc:>6.2f}%     ", end='')
            print()

    # ==================== 3. 混淆矩阵 ====================
    print("\n" + "="*80)
    print("3. 混淆矩阵 (归一化)")
    print("="*80)

    for model_name, res in results.items():
        if 'confusion_matrix' in res:
            cm = res['confusion_matrix']
            cm_ratio = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

            print(f"\n{model_name}:")
            print("    " + "  ".join([f"{name[:4]}" for name in FAULT_NAMES]))
            for i, name in enumerate(FAULT_NAMES):
                row = "  ".join([f"{cm_ratio[i, j]:.2f}" for j in range(len(FAULT_NAMES))])
                print(f"{name[:4]}  {row}")

    # ==================== 4. 分类报告详细指标 ====================
    print("\n" + "="*80)
    print("4. 分类报告 (F1-Score, Precision, Recall)")
    print("="*80)

    for model_name, res in results.items():
        if 'classification_report' in res:
            report = res['classification_report']
            print(f"\n{model_name}:")
            print(f"  准确率: {res['accuracy']*100:.2f}%")
            print(f"  Macro F1: {report.get('macro avg', {}).get('f1-score', 0):.4f}")
            print(f"  Weighted F1: {report.get('weighted avg', {}).get('f1-score', 0):.4f}")

    # ==================== 5. 最佳和最差表现 ====================
    print("\n" + "="*80)
    print("5. 最佳和最差表现")
    print("="*80)

    # 最佳模型
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    worst_model = min(results.items(), key=lambda x: x[1]['accuracy'])

    print(f"\n最佳模型: {best_model[0]} - 准确率: {best_model[1]['accuracy']*100:.2f}%")
    print(f"最差模型: {worst_model[0]} - 准确率: {worst_model[1]['accuracy']*100:.2f}%")

    # 各类故障的最佳表现
    if per_class_results:
        print("\n各类故障的最佳模型:")
        for cls_idx, fault_name in enumerate(FAULT_NAMES):
            best_acc = -1
            best_name = ""
            for model_name, per_class in per_class_results.items():
                acc = per_class.get(cls_idx, 0)
                if acc > best_acc:
                    best_acc = acc
                    best_name = model_name
            print(f"  {fault_name}: {best_name} ({best_acc*100:.2f}%)")

    # ==================== 6. 训练时间分析 ====================
    print("\n" + "="*80)
    print("6. 训练时间分析")
    print("="*80)

    time_df = pd.DataFrame([
        {'Model': name, 'Train Time (s)': res['train_time']}
        for name, res in results.items()
    ]).sort_values('Train Time (s)')
    print(time_df.to_string(index=False))

    # ==================== 7. 模型类型对比 ====================
    print("\n" + "="*80)
    print("7. 深度学习 vs 传统机器学习")
    print("="*80)

    dl_models = ['LSTM', 'GRU', 'CNN', 'Transformer']
    ml_models = ['SVM', 'RF', 'KNN']

    dl_acc = [results[m]['accuracy'] for m in dl_models if m in results]
    ml_acc = [results[m]['accuracy'] for m in ml_models if m in results]

    if dl_acc:
        print(f"深度学习平均准确率: {np.mean(dl_acc)*100:.2f}%")
        print(f"  最佳: {max(dl_acc)*100:.2f}%")
    if ml_acc:
        print(f"传统机器学习平均准确率: {np.mean(ml_acc)*100:.2f}%")
        print(f"  最佳: {max(ml_acc)*100:.2f}%")

    # ==================== 8. 保存CSV ====================
    print("\n" + "="*80)
    print("8. 保存结果到CSV")
    print("="*80)

    # 保存总体结果
    df.to_csv('./results/benchmark_summary.csv', index=False)
    print("已保存: ./results/benchmark_summary.csv")

    # 保存每类故障结果
    if per_class_results:
        per_class_df = pd.DataFrame({
            'Fault_Type': FAULT_NAMES
        })
        for model_name in per_class_results.keys():
            per_class_df[model_name] = [per_class_results[model_name].get(i, 0)*100 for i in range(len(FAULT_NAMES))]
        per_class_df.to_csv('./results/per_class_accuracy.csv', index=False)
        print("已保存: ./results/per_class_accuracy.csv")

    return results


def print_per_class_accuracy_table(results):
    """
    打印每类故障准确率表格（论文用）
    """
    print("\n" + "="*80)
    print("论文用: 每类故障准确率表格")
    print("="*80)

    # 提取每类准确率
    per_class_results = {}
    for model_name, res in results.items():
        if 'per_class_accuracy' in res:
            per_class_results[model_name] = res['per_class_accuracy']
        else:
            if 'confusion_matrix' in res and 'y_test' in res:
                cm = res['confusion_matrix']
                per_class = {}
                for cls in range(len(FAULT_NAMES)):
                    mask = (res['y_test'] == cls)
                    if np.sum(mask) > 0:
                        per_class[cls] = cm[cls, cls] / np.sum(mask)
                    else:
                        per_class[cls] = 0.0
                per_class_results[model_name] = per_class

    # 论文表格格式
    print("\n| Fault Type | " + " | ".join(per_class_results.keys()) + " |")
    print("|" + "---------|" + "---------|" * len(per_class_results))

    for cls_idx, fault_name in enumerate(FAULT_NAMES):
        row = f"| {fault_name} "
        for model_name in per_class_results.keys():
            acc = per_class_results[model_name].get(cls_idx, 0) * 100
            row += f"| {acc:.2f} "
        row += "|"
        print(row)

    # 添加平均行
    row = "| **Average** "
    for model_name in per_class_results.keys():
        avg_acc = np.mean([per_class_results[model_name].get(i, 0) for i in range(len(FAULT_NAMES))]) * 100
        row += f"| **{avg_acc:.2f}** "
    row += "|"
    print(row)


def print_confusion_pairs(results):
    """
    打印最易混淆的故障对
    """
    print("\n" + "="*80)
    print("最易混淆的故障对")
    print("="*80)

    # 使用SVM的混淆矩阵（或其他模型）
    model_name = 'SVM'
    if model_name in results and 'confusion_matrix' in results[model_name]:
        cm = results[model_name]['confusion_matrix']
        cm_ratio = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        pairs = []
        for i in range(len(FAULT_NAMES)):
            for j in range(i+1, len(FAULT_NAMES)):
                avg_misclass = (cm_ratio[i, j] + cm_ratio[j, i]) / 2
                if avg_misclass > 0.05:
                    pairs.append((FAULT_NAMES[i], FAULT_NAMES[j], avg_misclass * 100))

        pairs = sorted(pairs, key=lambda x: x[2], reverse=True)

        print(f"\n模型: {model_name}")
        print("| 故障1 | 故障2 | 混淆率 |")
        print("|-------|-------|--------|")
        for pair in pairs[:10]:
            print(f"| {pair[0]} | {pair[1]} | {pair[2]:.2f}% |")
    else:
        print(f"未找到 {model_name} 的混淆矩阵")


if __name__ == "__main__":
    results = load_and_print_results()

    if results:
        print_per_class_accuracy_table(results)
        print_confusion_pairs(results)

        print("\n" + "="*80)
        print("输出完成！")
        print("="*80)