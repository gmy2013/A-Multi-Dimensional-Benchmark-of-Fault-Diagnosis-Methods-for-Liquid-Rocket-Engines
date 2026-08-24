"""
读取并输出 cross_unit_experiments_results.pkl 的完整结果
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import FAULT_NAMES


def load_and_print_cross_unit_results():
    """
    读取并打印 cross_unit_experiments_results.pkl 的完整内容
    """
    print("="*80)
    print("读取 cross_unit_experiments_results.pkl")
    print("="*80)

    # 加载结果
    try:
        with open('./results/cross_unit_experiments_results.pkl', 'rb') as f:
            results = pickle.load(f)
    except FileNotFoundError:
        try:
            with open('results/cross_unit_experiments_results.pkl', 'rb') as f:
                results = pickle.load(f)
        except FileNotFoundError:
            print("错误: 找不到 cross_unit_experiments_results.pkl 文件")
            print("请先运行 exp2_cross_unit.py")
            return None

    print(f"\n成功加载 {len(results)} 个跨机组实验")
    print("="*80)

    # ==================== 1. 总体跨机组结果汇总 ====================
    print("\n" + "="*80)
    print("1. 跨机组实验总体结果")
    print("="*80)

    summary = []
    for exp_name, exp_results in results.items():
        for model_name, res in exp_results.items():
            summary.append({
                'Experiment': exp_name,
                'Model': model_name,
                'Accuracy (%)': res['accuracy'] * 100,
                'Train Time (s)': res['train_time']
            })

    df = pd.DataFrame(summary).sort_values(['Experiment', 'Accuracy (%)'], ascending=[True, False])
    print(df.to_string(index=False))

    # ==================== 2. 按机组组合汇总 ====================
    print("\n" + "="*80)
    print("2. 按机组组合汇总")
    print("="*80)

    # 提取所有模型
    all_models = set()
    for exp_results in results.values():
        all_models.update(exp_results.keys())
    all_models = sorted(all_models)

    # 创建汇总表
    print(f"\n{'组合':<20}", end='')
    for model in all_models:
        print(f"{model:<12}", end='')
    print()
    print("-" * (20 + 12 * len(all_models)))

    for exp_name, exp_results in results.items():
        print(f"{exp_name:<20}", end='')
        for model in all_models:
            if model in exp_results:
                acc = exp_results[model]['accuracy'] * 100
                print(f"{acc:>6.2f}%     ", end='')
            else:
                print(f"{'N/A':<12}", end='')
        print()

    # ==================== 3. 与同机组基准对比 ====================
    print("\n" + "="*80)
    print("3. 跨机组 vs 同机组性能对比")
    print("="*80)

    # 尝试加载基准测试结果
    benchmark_results = None
    try:
        with open('./results/benchmark_experiments_results.pkl', 'rb') as f:
            benchmark_results = pickle.load(f)
    except:
        try:
            with open('results/benchmark_experiments_results.pkl', 'rb') as f:
                benchmark_results = pickle.load(f)
        except:
            print("警告: 找不到 benchmark_experiments_results.pkl，跳过对比")

    if benchmark_results:
        print("\n| 模型 | 同机组 (%) | 跨机组平均 (%) | 下降 (%) |")
        print("|------|-----------|---------------|---------|")

        for model in ['SVM', 'LSTM']:
            if model in benchmark_results:
                baseline = benchmark_results[model]['accuracy'] * 100

                # 计算跨机组平均
                cross_accs = []
                for exp_results in results.values():
                    if model in exp_results:
                        cross_accs.append(exp_results[model]['accuracy'] * 100)
                if cross_accs:
                    avg_cross = np.mean(cross_accs)
                    drop = baseline - avg_cross
                    print(f"| {model} | {baseline:.2f} | {avg_cross:.2f} | {drop:.2f} |")

    # ==================== 4. 各模型跨机组稳定性分析 ====================
    print("\n" + "="*80)
    print("4. 各模型跨机组稳定性分析")
    print("="*80)

    for model in all_models:
        accs = []
        for exp_results in results.values():
            if model in exp_results:
                accs.append(exp_results[model]['accuracy'] * 100)

        if accs:
            print(f"\n{model}:")
            print(f"  跨机组准确率: {accs}")
            print(f"  均值: {np.mean(accs):.2f}%")
            print(f"  标准差: {np.std(accs):.2f}%")
            print(f"  最小值: {min(accs):.2f}%")
            print(f"  最大值: {max(accs):.2f}%")
            print(f"  波动范围: {max(accs) - min(accs):.2f}%")

    # ==================== 5. 最佳跨机组模型识别 ====================
    print("\n" + "="*80)
    print("5. 最佳跨机组模型")
    print("="*80)

    # 计算各模型在所有跨机组实验中的平均准确率
    avg_accs = {}
    for model in all_models:
        accs = []
        for exp_results in results.values():
            if model in exp_results:
                accs.append(exp_results[model]['accuracy'] * 100)
        if accs:
            avg_accs[model] = np.mean(accs)

    sorted_models = sorted(avg_accs.items(), key=lambda x: x[1], reverse=True)
    print("\n跨机组平均准确率排名:")
    for i, (model, acc) in enumerate(sorted_models, 1):
        print(f"  {i}. {model}: {acc:.2f}%")

    # ==================== 6. 可视化分析 ====================
    print("\n" + "="*80)
    print("6. 生成可视化图表")
    print("="*80)

    # 6.1 跨机组准确率热力图
    if len(results) > 0 and len(all_models) > 0:
        # 创建热力图数据
        exp_names = list(results.keys())
        model_list = ['SVM', 'LSTM']  # 主要对比两种模型

        data = []
        for exp_name in exp_names:
            row = []
            for model in model_list:
                if model in results[exp_name]:
                    row.append(results[exp_name][model]['accuracy'] * 100)
                else:
                    row.append(np.nan)
            data.append(row)

        data = np.array(data)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(data, annot=True, fmt='.1f', cmap='RdYlGn',
                   xticklabels=model_list, yticklabels=exp_names,
                   ax=ax, vmin=30, vmax=85)
        ax.set_title('Cross-Unit Generalization Performance', fontsize=14)
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Training → Testing Configuration', fontsize=12)

        plt.tight_layout()
        plt.savefig('./results/cross_unit_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("已保存: ./results/cross_unit_heatmap.png")

    # 6.2 跨机组准确率柱状图
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(exp_names))
    width = 0.35

    svm_accs = []
    lstm_accs = []
    for exp_name in exp_names:
        if 'SVM' in results[exp_name]:
            svm_accs.append(results[exp_name]['SVM']['accuracy'] * 100)
        else:
            svm_accs.append(0)
        if 'LSTM' in results[exp_name]:
            lstm_accs.append(results[exp_name]['LSTM']['accuracy'] * 100)
        else:
            lstm_accs.append(0)

    bars1 = ax.bar(x - width/2, svm_accs, width, label='SVM', color='#3498db')
    bars2 = ax.bar(x + width/2, lstm_accs, width, label='LSTM', color='#e74c3c')

    ax.set_xlabel('Training → Testing Configuration', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Cross-Unit Accuracy Comparison: SVM vs LSTM', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 85)
    ax.grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bar, acc in zip(bars1, svm_accs):
        if acc > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    for bar, acc in zip(bars2, lstm_accs):
        if acc > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('./results/cross_unit_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("已保存: ./results/cross_unit_comparison.png")

    # ==================== 7. 论文用表格 ====================
    print("\n" + "="*80)
    print("7. 论文用表格")
    print("="*80)

    print("\n| 训练机组 | 测试机组 | SVM (%) | LSTM (%) | 下降 (%) |")
    print("|---------|---------|---------|----------|---------|")

    for exp_name, exp_results in results.items():
        parts = exp_name.split('→')
        train = parts[0] if len(parts) > 0 else exp_name
        test = parts[1] if len(parts) > 1 else ''

        svm_acc = exp_results['SVM']['accuracy'] * 100 if 'SVM' in exp_results else 0
        lstm_acc = exp_results['LSTM']['accuracy'] * 100 if 'LSTM' in exp_results else 0

        # 计算下降（相对于同机组基准）
        # 这里使用同机组最高值作为基准
        if benchmark_results:
            baseline_svm = benchmark_results['SVM']['accuracy'] * 100
            baseline_lstm = benchmark_results['LSTM']['accuracy'] * 100
            svm_drop = baseline_svm - svm_acc
            lstm_drop = baseline_lstm - lstm_acc
        else:
            svm_drop = 0
            lstm_drop = 0

        print(f"| {train} | {test} | {svm_acc:.2f} | {lstm_acc:.2f} | {lstm_drop:.2f} |")

    # ==================== 8. 保存CSV ====================
    print("\n" + "="*80)
    print("8. 保存结果到CSV")
    print("="*80)

    df.to_csv('./results/cross_unit_summary.csv', index=False)
    print("已保存: ./results/cross_unit_summary.csv")

    # ==================== 9. 关键结论 ====================
    print("\n" + "="*80)
    print("9. 关键结论")
    print("="*80)

    if len(sorted_models) >= 2:
        print(f"\n1. 最佳跨机组模型: {sorted_models[0][0]} ({sorted_models[0][1]:.2f}%)")
        print(f"   {sorted_models[0][0]} 优于 {sorted_models[1][0]} {sorted_models[0][1] - sorted_models[1][1]:.2f}%")

    # 计算SVM和LSTM的差距
    if 'SVM' in avg_accs and 'LSTM' in avg_accs:
        gap = avg_accs['SVM'] - avg_accs['LSTM']
        print(f"\n2. SVM跨机组平均准确率 ({avg_accs['SVM']:.2f}%)")
        print(f"   LSTM跨机组平均准确率 ({avg_accs['LSTM']:.2f}%)")
        print(f"   SVM比LSTM高 {gap:.2f}%")
        if gap > 10:
            print(f"   -> SVM跨机组泛化能力显著优于LSTM")

    # 计算跨机组性能下降
    if benchmark_results and 'SVM' in benchmark_results and 'LSTM' in benchmark_results:
        baseline_svm = benchmark_results['SVM']['accuracy'] * 100
        baseline_lstm = benchmark_results['LSTM']['accuracy'] * 100
        avg_svm = avg_accs.get('SVM', 0)
        avg_lstm = avg_accs.get('LSTM', 0)

        drop_svm = baseline_svm - avg_svm
        drop_lstm = baseline_lstm - avg_lstm

        print(f"\n3. 跨机组性能下降:")
        print(f"   SVM: {baseline_svm:.2f}% → {avg_svm:.2f}% (下降 {drop_svm:.2f}%)")
        print(f"   LSTM: {baseline_lstm:.2f}% → {avg_lstm:.2f}% (下降 {drop_lstm:.2f}%)")

    return results


def print_cross_unit_table_latex(results):
    """
    生成LaTeX格式的跨机组结果表格
    """
    print("\n" + "="*80)
    print("LaTeX格式表格")
    print("="*80)

    print("\n\\begin{table}[htbp]")
    print("\\centering")
    print("\\caption{Cross-Unit Generalization Performance}")
    print("\\begin{tabular}{|c|c|c|c|c|}")
    print("\\hline")
    print("\\textbf{Training Unit} & \\textbf{Testing Unit} & \\textbf{SVM (\\%)} & \\textbf{LSTM (\\%)} & \\textbf{Drop (\\%)} \\\\")
    print("\\hline")

    for exp_name, exp_results in results.items():
        parts = exp_name.split('→')
        train = parts[0] if len(parts) > 0 else exp_name
        test = parts[1] if len(parts) > 1 else ''

        svm_acc = exp_results['SVM']['accuracy'] * 100 if 'SVM' in exp_results else 0
        lstm_acc = exp_results['LSTM']['accuracy'] * 100 if 'LSTM' in exp_results else 0
        drop = 0  # 这里可以计算下降

        print(f"{train} & {test} & {svm_acc:.2f} & {lstm_acc:.2f} & {drop:.2f} \\\\")

    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == "__main__":
    results = load_and_print_cross_unit_results()

    if results:
        print_cross_unit_table_latex(results)

        print("\n" + "="*80)
        print("输出完成！")
        print("="*80)