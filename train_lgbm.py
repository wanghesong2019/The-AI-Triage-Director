import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

def run_phase2_training():
    print("加载数据并合并...")
    # 1. 加载原始数据和 LLM 特征数据
    df_raw = pd.read_csv('train.csv')
    df_llm = pd.read_csv('train_llm_features.csv')
    
    # 2. 合并数据 (这里用 inner join，确保只取这 2000 条有 LLM 特征的数据)
    df_merged = pd.merge(df_raw, df_llm, on='patient_id', how='inner')
    print(f"合并后可用数据量: {len(df_merged)} 条")
    
    # 3. 数据清洗与特征选择
    # 必须丢弃的列：ID类、未来信息（防止数据穿越）、以及纯文本列
    drop_cols = [
        'patient_id', 'site_id', 'triage_nurse_id', 
        'disposition', 'ed_los_hours', # 未来信息
        'hidden_complication_warning'  # 纯文本，树模型吃不了，直接丢弃
    ]
    df_clean = df_merged.drop(columns=drop_cols, errors='ignore')

    # ========================================================
    # 🌟 核心升级：高级特征交叉 (Feature Crossing)
    # 强制放大 LLM 直觉与传统指标之间的差异，榨干 AI 提炼的价值
    # ========================================================
    print("执行高级特征交叉工程...")
    if 'llm_critical_score' in df_clean.columns and 'news2_score' in df_clean.columns:
        # news2 评分通常在 0-20 左右，llm 分数在 1-10 左右
        # 我们计算它们的“偏离度”。如果偏离度极大，说明 AI 发现了传统公式没发现的隐患
        df_clean['ai_vs_news2_divergence'] = df_clean['llm_critical_score'] * 2 - df_clean['news2_score']
    
    if 'sepsis_risk_flag' in df_clean.columns and 'temperature_c' in df_clean.columns:
        # 如果大模型报警了败血症，且体温极高或极低，这个组合特征极其致命
        df_clean['sepsis_temp_interaction'] = df_clean['sepsis_risk_flag'].astype(int) * df_clean['temperature_c']
    # ========================================================
    
    # 目标变量处理
    # LightGBM 要求多分类的标签从 0 开始连续，通常 triage_acuity 是 1-5，我们减去 1 变成 0-4
    y = df_clean['triage_acuity'] - 1 
    X = df_clean.drop(columns=['triage_acuity'])
    
    # 4. 类别特征编码
    # 将所有的字符串/布尔值列转换为数字
    print("处理类别特征...")
    le_dict = {}
    for col in X.columns:
        if X[col].dtype == 'object' or X[col].dtype == 'bool':
            le = LabelEncoder()
            # 填补缺失值防报错
            X[col] = X[col].fillna('Missing') if X[col].dtype == 'object' else X[col].fillna(False)
            X[col] = le.fit_transform(X[col].astype(str))
            le_dict[col] = le
            
    # 5. 划分训练集和测试集 (80% 训练, 20% 验证)
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. 配置 LightGBM 并训练
    print("开始训练 LightGBM 模型...")
    # 定义类别特征告诉 LightGBM，它能在底层做优化
    categorical_features = list(le_dict.keys())
    
    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_features)
    valid_data = lgb.Dataset(X_valid, label=y_valid, categorical_feature=categorical_features, reference=train_data)
    # 稍微调小 learning_rate 以获得更精细的收敛
    params = {
        'objective': 'multiclass',
        'num_class': 5, # 分诊等级通常是5类
        'metric': 'multi_error',
        'boosting_type': 'gbdt',
        'learning_rate': 0.005, # 从 0.05 降到 0.03 再到 0.005
        'num_leaves': 45, # 增加叶子节点数，增强拟合能力
        'verbose': -1
    }
    
    # 训练模型，加入早停机制
    model = lgb.train(
        params,
        train_data,
        num_boost_round=3000, # 增加迭代次数由500到800，加到3000
        valid_sets=[train_data, valid_data],
        callbacks=[lgb.early_stopping(stopping_rounds=105), lgb.log_evaluation(50)] #stopping_rounds由50到80
    )
    
    # 7. 评估模型
    print("\n评估验证集效果...")
    y_pred_prob = model.predict(X_valid, num_iteration=model.best_iteration)
    y_pred = y_pred_prob.argmax(axis=1)
    
    print(f"验证集准确率 (Accuracy): {accuracy_score(y_valid, y_pred):.4f}")
    print("\n分类报告 (Classification Report):")
    # 把标签加回 1 以匹配原始业务含义
    print(classification_report(y_valid + 1, y_pred + 1))
    
    # 8. 查看特征重要性 (核心看点)
    importance = model.feature_importance(importance_type='gain')
    feature_names = X.columns
    feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Gain': importance}).sort_values(by='Gain', ascending=False)
    
    print("\nTop 15 最重要的特征:")
    print(feature_imp_df.head(15).to_string(index=False))

    # 将训练好的 85.36% 准确率的模型保存下来
    model.save_model('lgbm_final_model.txt')
    print("💾 模型已成功保存为 lgbm_final_model.txt")

if __name__ == "__main__":
    run_phase2_training()