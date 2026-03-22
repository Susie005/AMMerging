import torch
import os
from collections import OrderedDict
from transformers import CLIPModel, AutoModel

os.environ['HF_HOME'] = '/root/autodl-tmp/huggingface_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_ENDPOINT'] = 'https://hf-mirror.com'

vision_tasks = ['sun', 'cars', 'resisc', 'eurosat', 'svhn', 'gtsrb', 'mnist', 'dtd']

def prepare_all_models():
    """
    从Hugging Face Hub下载预训练和微调模型，
    将微调后的纯视觉模型重塑为完整的CLIP模型结构，
    并将所有模型保存到本地磁盘以供后续实验使用。
    """
    # --- 1. 加载所有模型到内存 ---
    model_name = "openai/clip-vit-base-patch32"
    print(f"正在加载预训练模型: {model_name}")
    pretrained_model = CLIPModel.from_pretrained(model_name)

    print("\n正在从 Hugging Face Hub 加载8个微调模型...")
    finetuned_models_hub = {
        'eurosat': "tanganke/clip-vit-base-patch32_eurosat",
        'gtsrb': "tanganke/clip-vit-base-patch32_gtsrb",
        'sun': "tanganke/clip-vit-base-patch32_sun397",
        'cars': "tanganke/clip-vit-base-patch32_stanford-cars",
        'resisc': "tanganke/clip-vit-base-patch32_resisc45",
        'dtd': "tanganke/clip-vit-base-patch32_dtd",
        'mnist': "tanganke/clip-vit-base-patch32_mnist",
        'svhn': "tanganke/clip-vit-base-patch32_svhn",
    }
    
    loaded_finetuned_models = OrderedDict()
    for task in vision_tasks:
        hub_name = finetuned_models_hub[task]
        print(f" -> 加载: {hub_name}")
        loaded_finetuned_models[task] = AutoModel.from_pretrained(hub_name)
    print("所有模型加载完毕。")

    # --- 2. 重塑并保存所有模型 ---
    models_dir = "./models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    # 保存预训练模型
    pretrained_checkpoint = os.path.join(models_dir, "pretrained.pt")
    if not os.path.exists(pretrained_checkpoint):
        print(f"\n正在保存预训练模型到: {pretrained_checkpoint}")
        torch.save(pretrained_model, pretrained_checkpoint)
    else:
        print(f"\n预训练模型文件已存在，跳过保存。")

    # 遍历每个微调后的纯视觉模型，将其权重放入一个完整的CLIPModel框架中
    for task, finetuned_vision_model in loaded_finetuned_models.items():
        checkpoint_path = os.path.join(models_dir, f"finetuned-{task}.pt")

        if not os.path.exists(checkpoint_path):
            print(f" -> 正在重塑并保存 {task} 模型到: {checkpoint_path}")
            full_finetuned_model = CLIPModel.from_pretrained(model_name)
            vision_state_dict = finetuned_vision_model.state_dict()
            prefixed_vision_state_dict = {
                f"vision_model.{key}": value 
                for key, value in vision_state_dict.items()
            }
            full_finetuned_model.load_state_dict(prefixed_vision_state_dict, strict=False)
            torch.save(full_finetuned_model, checkpoint_path)
        else:
            print(f" -> {task} 的重塑模型文件已存在，跳过。")
            
    print("\n所有模型文件均已成功准备就绪！")