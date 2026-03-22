import torch
import os
from transformers import CLIPModel,CLIPConfig

os.environ['HF_DATASETS_OFFLINE'] = "1"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_ENDPOINT'] = 'https://hf-mirror.com'

from data import vision_tasks, vision_datasets, processor
from task_vectors import TaskVector
from evaluate import evaluate_vision_classification


device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    models_dir = "./models"
    
    # --- 1. 定义并检查本地模型文件路径 ---
    pretrained_checkpoint = os.path.join(models_dir, "pretrained.pt")
    finetuned_checkpoints = {
        task: os.path.join(models_dir, f"finetuned-{task}.pt")
        for task in vision_tasks
    }

    if not os.path.exists(pretrained_checkpoint) or not all(os.path.exists(p) for p in finetuned_checkpoints.values()):
        print("错误：模型文件未找到！")
        return
        
    print(f"使用设备: {device}")

    # --- 2. 创建并合并任务向量 ---
    print("\n--- 正在为每个任务创建任务向量 ---")
    task_vectors = [
        TaskVector(pretrained_checkpoint=pretrained_checkpoint, finetuned_checkpoint=fp)
        for fp in finetuned_checkpoints.values()
    ]

    print(f"\n--- 正在合并 {len(task_vectors)} 个任务向量 ---")
    merged_task_vector = sum(task_vectors[1:], start=task_vectors[0])
    print("任务向量合并完成。")

    # --- 3. 应用合并向量，生成新模型 ---
    scaling_coef = 0.2
    print(f"\n--- 正在将合并向量应用到预训练模型 (缩放系数: {scaling_coef}) ---")
    model_identifier = "openai/clip-vit-base-patch32" 
    
    # 从本地缓存加载模型的配置(config)文件
    config = CLIPConfig.from_pretrained(model_identifier, local_files_only=True)
    
    # 根据配置创建模型结构
    pretrained_model_structure = CLIPModel(config)
    print("模型结构创建成功。")

    # 从 .pt 文件中加载权重字典
    print(f"--- 正在从 '{pretrained_checkpoint}' 加载权重 ---")
    pretrained_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
    
    # 5. 将权重加载到模型中
    pretrained_model_structure.load_state_dict(pretrained_state_dict)
    pretrained_model_obj = pretrained_model_structure
    print("预训练模型加载成功。")

    merged_model = merged_task_vector.apply_to(pretrained_model_obj, scaling_coef=scaling_coef)
    print("已成功生成合并模型。")

    # --- 4. 评估合并后模型的性能 ---
    print("\n--- 开始在8个视觉任务上评估【合并后】模型的性能 ---")
    total_acc=0.0
    for task, dataset in zip(vision_tasks, vision_datasets):
        print(f"\n正在评估任务: {task.upper()}")
        
        accuracy = evaluate_vision_classification(
            model=merged_model,
            processor=processor,
            dataset=dataset
        )
        
        accuracy_percent = accuracy.item() * 100
        total_acc += accuracy_percent
        
        print(f"任务 '{task}' 的准确率: {accuracy_percent:.2f}%")

    # --- 5. 打印最终结果 ---
    print("\n\n--- 所有任务评估完成 ---")
    print("合并模型在各个测试集上的准确率总结:")
    print("------------------------------------")
    print(f"平均准确率 ： {total_acc/8:.2f}%")
    print("------------------------------------")

if __name__ == '__main__':
    main()