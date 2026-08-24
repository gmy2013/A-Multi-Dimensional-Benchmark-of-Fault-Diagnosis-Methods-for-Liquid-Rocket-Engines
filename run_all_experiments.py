"""
一键运行所有实验 - 包含小样本学习
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import RESULT_DIR
from experiments import run_standard_experiments
from cross_unit import run_cross_unit_experiments
from data_efficiency import run_data_efficiency_experiments_simple
from exp_few_shot import run_few_shot_experiment


def run_all():
    """
    运行所有实验
    """
    print("="*60)
    print("XJTU-REF 完整基准测试")
    print("="*60)
    print("\n实验列表:")
    print("  1. 标准故障分类实验 (所有模型)")
    print("  2. 跨机组泛化实验")
    print("  3. 数据效率实验")
    print("  4. 小样本学习实验 (新增)")
    print("="*60)

    start_time = time.time()

    # 实验1: 标准实验
    print("\n" + "="*60)
    print("开始实验 1/4")
    print("="*60)
    #results1 = run_standard_experiments()

    # 实验2: 跨机组实验
    print("\n" + "="*60)
    print("开始实验 2/4")
    print("="*60)
    #results2 = run_cross_unit_experiments()

    # 实验3: 数据效率实验
    print("\n" + "="*60)
    print("开始实验 3/4")
    print("="*60)
    #results3 = run_data_efficiency_experiments_simple()

    # 实验4: 小样本学习实验
    print("\n" + "="*60)
    print("开始实验 4/4")
    print("="*60)
    results4 = run_few_shot_experiment()

    total_time = time.time() - start_time
    print("\n" + "="*60)
    print("所有实验完成！")
    print(f"总用时: {total_time/60:.2f} 分钟")
    print(f"结果保存目录: {RESULT_DIR}")
    print("="*60)


if __name__ == "__main__":
    run_all()