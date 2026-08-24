"""
小样本学习数据加载器 - 修复版
"""

import numpy as np
from sklearn.model_selection import train_test_split
from config import SEED, FAULT_NAMES


def prepare_few_shot_data(X_full, y_full, n_shots, num_classes=10, random_state=SEED):
    """
    准备小样本学习数据
    - n_shots: 每个类别选取的样本数
    - 返回支持集(support set)和查询集(query set)
    """
    support_X = []
    support_y = []
    query_X = []
    query_y = []

    # 对每个类别分别处理
    for cls in range(num_classes):
        cls_indices = np.where(y_full == cls)[0]
        cls_X = X_full[cls_indices]

        # 打乱顺序
        np.random.seed(random_state + cls)
        shuffled_idx = np.random.permutation(len(cls_X))
        cls_X = cls_X[shuffled_idx]

        # 如果该类别样本数小于n_shots，用全部样本作为支持集
        if len(cls_X) <= n_shots:
            support_X.extend(cls_X)
            support_y.extend([cls] * len(cls_X))
        else:
            # 取前n_shots个作为支持集
            support_X.extend(cls_X[:n_shots])
            support_y.extend([cls] * n_shots)
            # 剩余作为查询集
            query_X.extend(cls_X[n_shots:])
            query_y.extend([cls] * (len(cls_X) - n_shots))

    return np.array(support_X), np.array(support_y), np.array(query_X), np.array(query_y)


def prepare_few_shot_train_test(X, y, n_shots, test_size=0.3, random_state=SEED):
    """
    准备传统小样本训练/测试划分
    """
    # 获取支持集和查询集
    support_X, support_y, query_X, query_y = prepare_few_shot_data(
        X, y, n_shots, len(np.unique(y)), random_state
    )

    # 检查查询集是否为空
    if len(query_X) == 0:
        print(f"警告: N-shot={n_shots} 时查询集为空，无法进行训练/测试划分")
        # 返回原始数据作为训练集和测试集
        return support_X, support_y, support_X, support_y, support_X, support_y

    # 检查每个类别在查询集中的样本数
    from collections import Counter
    class_counts = Counter(query_y)
    min_count = min(class_counts.values())

    if min_count < 2:
        print(f"警告: N-shot={n_shots} 时查询集中某些类别样本少于2个 (最少: {min_count})")
        # 使用非分层划分
        try:
            val_X, test_X, val_y, test_y = train_test_split(
                query_X, query_y, test_size=test_size, random_state=random_state
            )
        except:
            # 如果划分失败，直接使用查询集作为测试集
            val_X, test_X = query_X, query_X
            val_y, test_y = query_y, query_y
    else:
        # 使用分层划分
        try:
            val_X, test_X, val_y, test_y = train_test_split(
                query_X, query_y, test_size=test_size,
                random_state=random_state, stratify=query_y
            )
        except ValueError as e:
            print(f"警告: 分层划分失败: {e}，使用非分层划分")
            val_X, test_X, val_y, test_y = train_test_split(
                query_X, query_y, test_size=test_size, random_state=random_state
            )

    return support_X, support_y, val_X, val_y, test_X, test_y


def prepare_few_shot_train_test_simple(X, y, n_shots, test_size=0.3, random_state=SEED):
    """
    准备小样本训练/测试 - 简化版，直接随机划分
    """
    support_X = []
    support_y = []
    test_X = []
    test_y = []

    # 对每个类别分别处理
    for cls in range(len(np.unique(y))):
        cls_indices = np.where(y == cls)[0]

        # 打乱
        np.random.seed(random_state + cls)
        shuffled_idx = np.random.permutation(len(cls_indices))
        cls_indices = cls_indices[shuffled_idx]

        # 取n_shots个作为支持集
        if len(cls_indices) <= n_shots:
            support_idx = cls_indices
            test_idx = cls_indices  # 如果没有足够样本，测试集也使用相同样本
        else:
            support_idx = cls_indices[:n_shots]
            test_idx = cls_indices[n_shots:]

        support_X.extend(X[support_idx])
        support_y.extend([cls] * len(support_idx))
        test_X.extend(X[test_idx])
        test_y.extend([cls] * len(test_idx))

    # 划分验证集
    if len(test_X) > 0:
        val_X, test_X, val_y, test_y = train_test_split(
            np.array(test_X), np.array(test_y),
            test_size=test_size, random_state=random_state
        )
    else:
        val_X, val_y = support_X, support_y
        test_X, test_y = support_X, support_y

    return np.array(support_X), np.array(support_y), np.array(val_X), np.array(val_y), np.array(test_X), np.array(test_y)


def augment_time_series(X, augmentation_type='all'):
    """
    时序数据增强
    """
    if len(X) == 0:
        return np.array([])

    X_augmented = []
    X_original = X.copy()

    for sample in X_original:
        # 原始样本
        X_augmented.append(sample)

        if augmentation_type in ['all', 'scaling']:
            # 幅度缩放
            scale_factor = np.random.uniform(0.8, 1.2)
            X_augmented.append(sample * scale_factor)

        if augmentation_type in ['all', 'time_shift']:
            # 时间平移
            shift = np.random.randint(-10, 10)
            shifted = np.roll(sample, shift, axis=0)
            if shift > 0:
                shifted[:shift] = 0
            elif shift < 0:
                shifted[shift:] = 0
            X_augmented.append(shifted)

        if augmentation_type in ['all', 'noise']:
            # 添加噪声
            noise = np.random.normal(0, 0.05, sample.shape)
            X_augmented.append(sample + noise)

        if augmentation_type in ['all', 'cropping']:
            # 随机裁剪后补齐
            crop_len = int(sample.shape[0] * np.random.uniform(0.7, 0.9))
            start = np.random.randint(0, sample.shape[0] - crop_len)
            cropped = sample[start:start+crop_len]
            pad_len = sample.shape[0] - crop_len
            cropped = np.pad(cropped, ((0, pad_len), (0, 0)), mode='edge')
            X_augmented.append(cropped)

    return np.array(X_augmented)


def prepare_episodic_data(X_full, y_full, n_ways, n_shots, n_queries, n_episodes, num_classes=10):
    """
    准备情景式小样本数据 (用于元学习)
    """
    episodes = []

    for episode in range(n_episodes):
        # 随机选择n_ways个类别
        classes = np.random.choice(num_classes, n_ways, replace=False)

        support_X = []
        support_y = []
        query_X = []
        query_y = []

        for cls_idx, cls in enumerate(classes):
            cls_indices = np.where(y_full == cls)[0]
            if len(cls_indices) < n_shots + n_queries:
                # 如果样本不足，使用带放回采样
                sampled_indices = np.random.choice(cls_indices, n_shots + n_queries, replace=True)
            else:
                sampled_indices = np.random.choice(cls_indices, n_shots + n_queries, replace=False)

            support_X.extend(X_full[sampled_indices[:n_shots]])
            support_y.extend([cls_idx] * n_shots)
            query_X.extend(X_full[sampled_indices[n_shots:]])
            query_y.extend([cls_idx] * n_queries)

        episodes.append({
            'support_X': np.array(support_X),
            'support_y': np.array(support_y),
            'query_X': np.array(query_X),
            'query_y': np.array(query_y)
        })

    return episodes