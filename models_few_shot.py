"""
小样本学习模型定义
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from config import SEED, NUM_CLASSES, SEQUENCE_LENGTH


# ==================== 基础分类器 (用于小样本微调) ====================

def create_few_shot_lstm(input_shape, num_classes=NUM_CLASSES):
    """轻量级LSTM用于小样本"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(32, activation='tanh', return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


def create_few_shot_cnn(input_shape, num_classes=NUM_CLASSES):
    """轻量级CNN用于小样本"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


# ==================== 元学习模型: ProtoNet ====================

class PrototypicalNetwork(Model):
    """
    原型网络 (Prototypical Network)
    通过计算查询样本到各类原型的距离进行分类
    """
    def __init__(self, encoder, num_classes, embedding_dim=64):
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

    def call(self, inputs, training=False):
        # 编码
        embeddings = self.encoder(inputs, training=training)
        return embeddings

    def compute_prototypes(self, support_embeddings, support_labels, n_ways):
        """计算各类原型"""
        prototypes = []
        for i in range(n_ways):
            mask = (support_labels == i)
            class_embeddings = support_embeddings[mask]
            prototype = tf.reduce_mean(class_embeddings, axis=0)
            prototypes.append(prototype)
        return tf.stack(prototypes)

    def classify(self, query_embeddings, prototypes):
        """基于距离分类"""
        # 计算欧氏距离
        distances = tf.norm(
            query_embeddings[:, tf.newaxis, :] - prototypes[tf.newaxis, :, :],
            axis=2
        )
        # 负距离作为logits
        return -distances


def create_protonet_encoder(input_shape, embedding_dim=64):
    """ProtoNet编码器"""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(embedding_dim, activation='relu')(x)
    x = layers.Dense(embedding_dim)(x)

    return Model(inputs=inputs, outputs=x)


# ==================== 元学习模型: MAML (简化版) ====================

class MAMLModel:
    """
    模型无关元学习 (Model-Agnostic Meta-Learning)
    通过元训练学习快速适应新任务的初始化参数
    """
    def __init__(self, base_model, inner_lr=0.01, outer_lr=0.001):
        self.base_model = base_model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.weights = base_model.get_weights()

    def inner_update(self, support_X, support_y, num_classes):
        """内循环更新：在支持集上快速适应"""
        # 复制模型权重
        temp_model = keras.models.clone_model(self.base_model)
        temp_model.set_weights(self.base_model.get_weights())
        temp_model.compile(
            optimizer=keras.optimizers.Adam(self.inner_lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # 在支持集上快速训练
        temp_model.fit(support_X, support_y, epochs=10, batch_size=32, verbose=0)
        return temp_model

    def meta_update(self, episodes):
        """外循环更新：在多个任务上更新元参数"""
        # 实现省略，需要复杂梯度计算
        pass


# ==================== 关系网络 (Relation Network) ====================

class RelationNetwork(Model):
    """
    关系网络：学习样本间的关系
    """
    def __init__(self, encoder, relation_module):
        super().__init__()
        self.encoder = encoder
        self.relation_module = relation_module

    def call(self, inputs, training=False):
        return self.encoder(inputs, training=training)

    def compute_relations(self, support_embeddings, query_embeddings):
        """计算查询样本与支持样本的关系得分"""
        n_queries = tf.shape(query_embeddings)[0]
        n_support = tf.shape(support_embeddings)[0]

        # 扩展维度以计算成对关系
        query_expanded = tf.tile(query_embeddings[:, tf.newaxis, :], [1, n_support, 1])
        support_expanded = tf.tile(support_embeddings[tf.newaxis, :, :], [n_queries, 1, 1])

        # 拼接
        pairs = tf.concat([query_expanded, support_expanded], axis=-1)

        # 关系模块计算得分
        relations = self.relation_module(pairs)
        return tf.squeeze(relations, axis=-1)


def create_relation_encoder(input_shape, embedding_dim=64):
    """关系网络编码器"""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(embedding_dim, activation='relu')(x)

    return Model(inputs=inputs, outputs=x)


def create_relation_module():
    """关系模块"""
    inputs = layers.Input(shape=(None, 128))  # 128 = 64 + 64
    x = layers.Dense(64, activation='relu')(inputs)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs=inputs, outputs=outputs)


# ==================== 模型工厂 ====================

def get_few_shot_model(method, input_shape, num_classes=NUM_CLASSES):
    """
    获取小样本学习模型
    """
    if method == 'LSTM':
        return create_few_shot_lstm(input_shape, num_classes)
    elif method == 'CNN':
        return create_few_shot_cnn(input_shape, num_classes)
    elif method == 'SVM':
        return SVC(kernel='linear', C=1.0, random_state=SEED)
    elif method == 'RF':
        return RandomForestClassifier(n_estimators=50, random_state=SEED)
    elif method == 'KNN':
        return KNeighborsClassifier(n_neighbors=3)
    elif method == 'ProtoNet':
        encoder = create_protonet_encoder(input_shape)
        return PrototypicalNetwork(encoder, num_classes)
    elif method == 'RelationNet':
        encoder = create_relation_encoder(input_shape)
        relation_module = create_relation_module()
        return RelationNetwork(encoder, relation_module)
    else:
        raise ValueError(f"Unknown method: {method}")