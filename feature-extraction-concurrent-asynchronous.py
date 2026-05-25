import asyncio
import pandas as pd
import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
import os
import csv

# ==========================================
# 前置准备：设置异步 API 客户端
# ==========================================
# 替换成你真实的 API Key 和 第三方接口地址
# YOUR_API_KEY = "sk-eUV4RepuMl2mOWLKF1Ea7aC973C54e86Af987fD09171E5E9" 
# YOUR_BASE_URL = "https://taisure.com/v1" 

# https://platform.deepseek.com/api_keys页面上的Triagegeist-api-key
YOUR_API_KEY = "sk-fe50e1a1e2bb466597de478fce201f65"
YOUR_BASE_URL = "https://api.deepseek.com/v1"


# 初始化【异步】OpenAI 客户端
base_client = AsyncOpenAI(
    api_key=YOUR_API_KEY,
    base_url=YOUR_BASE_URL
)

# 使用 instructor 包装它，并强制使用 JSON 模式 (完美规避 Thinking Mode 冲突)
client = instructor.from_openai(base_client, mode=instructor.Mode.JSON)

# ==========================================
# 步骤 1：定义绝对的数据提取模版 (Schema)
# ==========================================
class ExpertDerivedFeatures(BaseModel):
    sepsis_risk_flag: bool = Field(
        ..., 
        description="如果患者生命体征（如高心率 > 90、异常体温 > 38 或 < 36、高呼吸频率 > 20）结合神志状态提示有败血症或严重感染风险，则为 True。"
    )
    cardiovascular_event_risk: str = Field(
        ...,
        description="基于年龄、血压、心率以及疼痛位置判断心血管急症风险，必须严格输出: 'High', 'Medium', 或 'Low'。"
    )
    hidden_complication_warning: str = Field(
        ...,
        description="简短的一句话（不超过10个词），指出该患者生命体征组合中最可能隐藏的致命并发症。如果没有明显风险，输出'无明显高危并发症'。"
    )
    llm_critical_score: int = Field(
        ...,
        ge=1, le=10,
        description="基于临床直觉，综合评估患者所有的生命体征和状态，给出一个 1-10 的危重度打分（10为随时有生命危险，1为完全正常）。"
    )

# ==========================================
# 步骤 2：并发控制与异步推理函数
# ==========================================
# 设置最大并发数。如果运行时频繁报 429 错，可以把这里调小 (如调到 15 或 10)
CONCURRENCY_LIMIT = 30
sem = asyncio.Semaphore(CONCURRENCY_LIMIT)
# 【核心新增：测试数据量配置】
# 设定你想处理的前 N 行数据量。如果准备处理全量 80000 条数据，请将其修改为 None
# TEST_SAMPLES_LIMIT = 2000
TEST_SAMPLES_LIMIT = None
async def generate_features_async(patient_id, clinical_data):
    """异步处理单条病历数据的核心函数"""
    async with sem: # 拿到“通行证”才能向服务器发请求，防止把 API 冲垮
        try:
            extracted_data = await client.chat.completions.create(
                model="deepseek-v4-flash", # 使用你验证过的高性价比模型
                response_model=ExpertDerivedFeatures,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位拥有20年经验的急诊科主治医师。你需要阅读患者的基础分诊表格数据，并利用你的临床医学常识推断出深层的医学特征，辅助下游的机器学习模型。请严格按照要求的 JSON 格式输出。"
                    },
                    {
                        "role": "user",
                        "content": f"请分析以下患者的结构化分诊数据：\n{clinical_data}"
                    }
                ],
                max_retries=3, # 遇到偶尔的格式错误会自动重试修复
            )
            
            result = extracted_data.model_dump()
            result['patient_id'] = patient_id
            return result
        except Exception as e:
            print(f"⚠️ API 请求彻底失败 [患者 {patient_id}]: {e}")
            # 如果彻底失败，也返回默认的安全值，绝不让整个程序崩溃！
            return {
                "patient_id": patient_id,
                "sepsis_risk_flag": False,
                "cardiovascular_event_risk": "Medium",
                "hidden_complication_warning": "API_ERROR",
                "llm_critical_score": 5
            }

# ==========================================
# 步骤 3：工业级批量处理流水线 (支持断点续传)
# ==========================================
async def main():
    print("🚀 启动工业级异步 LLM 特征工程流水线...\n")
    
    try:
        # df = pd.read_csv('train.csv')
        df = pd.read_csv('test.csv')
        print(f"📊 成功加载 train.csv，总数据量: {len(df)} 行")
    except FileNotFoundError:
        print("❌ 错误：找不到 train.csv 文件！")
        return
        
    # output_file = 'train_llm_features.csv'
    output_file = 'test_llm_features.csv'
    processed_ids = set()
    
    # 【核心逻辑：断点续传】扫描本地硬盘是否已有存档
    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file, usecols=['patient_id'])
        processed_ids = set(existing_df['patient_id'].tolist())
        print(f"📂 发现历史存档！已自动跳过 {len(processed_ids)} 条曾经处理过的数据。")
    else:
        # 如果是第一次跑，新建文件并写入表头
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['patient_id', 'sepsis_risk_flag', 'cardiovascular_event_risk', 'hidden_complication_warning', 'llm_critical_score'])
            
    # 过滤掉已经跑完的数据
    tasks_df = df[~df['patient_id'].isin(processed_ids)]

    # 【核心逻辑：只取前 N 行未处理的数据】
    if TEST_SAMPLES_LIMIT is not None and TEST_SAMPLES_LIMIT > 0:
        tasks_df = tasks_df.head(TEST_SAMPLES_LIMIT)
        print(f"🔬 测试模式开启：本次运行将只提取剩余队列中的前 {TEST_SAMPLES_LIMIT} 条数据。")
    
    # ⚠️ 教练提示：如果你想先切片跑个 1000 条看看效果，可以解除下面这行的注释：
    # tasks_df = tasks_df.head(1000)
    
    print(f"⏳ 剩余需要向 LLM 请求的队列长度: {len(tasks_df)} 条")
    
    if len(tasks_df) == 0:
        print("✅ 恭喜！所有数据已经全部处理完毕！")
        return

    # 将剩下的数据打包成异步任务队列
    tasks = []
    columns_to_drop = ['patient_id', 'site_id', 'triage_nurse_id', 'disposition', 'ed_los_hours', 'triage_acuity']
    for _, row in tasks_df.iterrows():
        patient_id = row['patient_id']
        clinical_data = row.drop(labels=columns_to_drop, errors='ignore').to_dict()
        tasks.append(generate_features_async(patient_id, clinical_data))
        
    print(f"⚡ 开始向 API 发起异步并发请求 (最大并发设定: {CONCURRENCY_LIMIT})...")
    
    # 【核心逻辑：实时落盘】一条条收网，回来一条就存一条
    success_count = 0
    with open(output_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # as_completed: 谁先处理完就先返回谁，极致榨干网络性能
        for future in asyncio.as_completed(tasks):
            result = await future
            if result:
                writer.writerow([
                    result['patient_id'],
                    result['sepsis_risk_flag'],
                    result['cardiovascular_event_risk'],
                    result['hidden_complication_warning'],
                    result['llm_critical_score']
                ])
                f.flush() # 强制写入硬盘！防断电神器！
                success_count += 1
                
                # 每跑完 100 条打印一次进度
                if success_count % 100 == 0:
                    print(f"💾 进度播报: 已安全落盘 {success_count} 条 LLM 特征。")

    print(f"🎉 任务结束！本次成功压榨出 {success_count} 条高质量专家特征，已全数保存在 {output_file} 中。")

if __name__ == "__main__":
    # 运行异步事件循环
    asyncio.run(main())