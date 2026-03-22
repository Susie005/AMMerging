import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from collections import OrderedDict
from transformers import CLIPModel, CLIPConfig

os.environ['HF_DATASETS_OFFLINE'] = "1"
os.environ['HF_HOME'] = '/root/autodl-tmp/huggingface_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_ENDPOINT'] = 'https://hf-mirror.com'

from data import vision_tasks, vision_datasets, data_texts, processor
from task_vectors import TaskVector
from evaluate import evaluate_vision_classification

device = "cuda" if torch.cuda.is_available() else "cpu"

class StructuredTaskMask(nn.Module):
    """
    这是一个核心模块，用于为每个任务的每个参数生成一个可学习的二元掩码(mask)。
    这个掩码决定了在最终合并模型时，是否要包含某个特定任务在某个特定参数上的更新。
    """
    def __init__(self, task_vectors, initial_alpha_value=5.0):
        """
        初始化函数。
        :param task_vectors: 包含所有任务向量的列表。
        :param initial_alpha_value: 掩码参数(alpha)的初始值，一个较大的正数会使得初始掩码更倾向于选择“1”（即包含该参数）。
        """
        super().__init__()
        self.alphas = nn.ParameterDict()
        num_tasks = len(task_vectors)
        
        template_vector = task_vectors[0].vector
        for key, param in template_vector.items():
            safe_key = key.replace('.', '_')
            
            initial_tensor = torch.full((num_tasks, *param.shape), initial_alpha_value)
            self.alphas[safe_key] = nn.Parameter(initial_tensor)

    def get_mask_for_key(self, key, temperature=1.0):
        """
        根据当前学习到的alpha值，为指定的参数层(key)生成一个二元掩码。
        :param key: 参数的名称。
        :param temperature: Gumbel-Softmax 函数的温度参数。温度越高，输出越接近均匀分布；温度越低，输出越接近 one-hot。
        :return: 一个与alpha形状相同的二元张量（值为0或1）。
        """
        safe_key = key.replace('.', '_')
        alpha_param = self.alphas[safe_key]
        
        logits = torch.stack([torch.zeros_like(alpha_param), alpha_param], dim=-1)
        #    'hard=True' 使得输出是真正的0和1，而不是概率值，同时在反向传播时使用其概率估计来计算梯度。
        one_hot_mask = F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)

        return one_hot_mask[..., 1]


import random
from torch.utils.data import Subset

def calculate_validation_loss(model, processor, dataset, sample_ratio=0.1, max_samples=200):
    """
    在部分验证集上计算模型的平均交叉熵损失。
    这个函数在训练循环中被调用，用于估计当前合并策略的“性能损失”(L_entropy)。
    由于在整个验证集上计算非常耗时，所以这里只随机抽取一小部分数据进行快速评估。
    """
    model.to(device)
    model.eval()  # 设置为评估模式
    texts = data_texts(dataset)
    num_classes = len(texts)
    num_templates = len(texts[0])

    # --- 从验证集中随机抽样一部分数据 ---
    n_total = len(dataset)
    n_sample = min(max_samples, int(n_total * sample_ratio))
    subset_indices = random.sample(range(n_total), n_sample) if n_sample < n_total else list(range(n_total))
    subset = Subset(dataset, subset_indices)

    # --- 定义数据加载器和损失函数 ---
    def collate_fn(batch):
        # 自定义数据整理函数，以适应CLIP模型的输入格式
        images = [item['image'].convert("RGB") for item in batch if item.get('image')]
        if not images:
            return {'skip': True}
        labels = [item["label"] for item in batch if item.get('image')]
        flatten_texts = [text for class_texts in texts for text in class_texts]
        inputs = processor(text=flatten_texts, images=images, return_tensors='pt', padding=True)
        inputs['label'] = torch.tensor(labels, dtype=torch.long)
        return inputs

    dataloader = torch.utils.data.DataLoader(subset, batch_size=32, collate_fn=collate_fn)
    loss_fct = nn.CrossEntropyLoss()
    total_loss = 0.0
    batch_count = 0

    with torch.no_grad():  # 在评估时关闭梯度计算，以节省内存和计算资源
        for batch in dataloader:
            if batch is None or batch.get('skip'):
                continue
            # --- 模型前向传播 ---
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                pixel_values=batch['pixel_values'].to(device)
            )
            # --- 计算损失 ---
            logits_per_image = outputs.logits_per_image
            # 将输出的logits reshape，并计算每个类别的平均logit
            logits_per_image = logits_per_image.view(-1, num_classes, num_templates)
            logits_per_class = logits_per_image.mean(dim=2)
            # 计算交叉熵损失
            loss = loss_fct(logits_per_class, batch['label'].to(device))
            total_loss += loss.item()
            batch_count += 1

    avg_loss = total_loss / batch_count if batch_count > 0 else 0.0
    return avg_loss


def main():
    # --- 超参数设置 ---
    SCALING_COEF = 0.2         # 合并任务向量时的缩放系数
    LEARNING_RATE = 0.005       # 优化掩码参数(alpha)的学习率
    EPOCHS = 50                # 训练轮数
    GUMBEL_TEMPERATURE = 2.0   # Gumbel-Softmax 的初始温度
    LAMBDA_SPARSITY = 15        # 稀疏度惩罚项的权重 (鼓励模型使用更少的参数)
    LAMBDA_OVERLAP = 1e-9     # 重叠度惩罚项的权重 (惩罚多个任务选择同一个参数)

    models_dir = "./models"
    
    # --- 1. 定义并检查模型文件路径 ---
    pretrained_checkpoint = os.path.join(models_dir, "pretrained.pt")
    finetuned_checkpoints = {
        task: os.path.join(models_dir, f"finetuned-{task}.pt")
        for task in vision_tasks
    }

    if not os.path.exists(pretrained_checkpoint) or not all(os.path.exists(p) for p in finetuned_checkpoints.values()):
        print("错误：模型文件未找到！")
        return
        
    print(f"使用设备: {device}")
    
    # --- 2. 加载预训练模型（作为合并的基础） ---
    # 这是加载只包含权重的.pt文件的标准做法：先创建模型结构，再加载权重。
    model_identifier = "openai/clip-vit-base-patch32" 
    config = CLIPConfig.from_pretrained(model_identifier, local_files_only=True)
    pretrained_model_structure = CLIPModel(config)
    print("模型结构创建成功。")
    print(f"--- 正在从 '{pretrained_checkpoint}' 加载权重 ---")
    pretrained_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
    pretrained_model_structure.load_state_dict(pretrained_state_dict)
    pretrained_model_obj = pretrained_model_structure
    print("预训练模型加载成功。")

    # --- 3. 为每个任务创建任务向量 ---
    print("\n--- 正在为每个任务创建任务向量 ---")
    task_vectors = [
        TaskVector(pretrained_checkpoint=pretrained_checkpoint, finetuned_checkpoint=fp)
        for fp in finetuned_checkpoints.values()
    ]
    
    # --- 4. 初始化掩码生成器和优化器 ---
    # 实例化我们定义的可学习掩码模块
    task_mask_generator = StructuredTaskMask(task_vectors).to(device)
    # 定义优化器，它的目标是更新 task_mask_generator 中的所有 'alphas' 参数
    optimizer = torch.optim.Adam(task_mask_generator.parameters(), lr=LEARNING_RATE)
    
    print(f"\n--- 开始优化任务掩码 (共 {EPOCHS} 轮) ---")
    print(f"学习率: {LEARNING_RATE}, λ_sparsity: {LAMBDA_SPARSITY}, λ_overlap: {LAMBDA_OVERLAP}")
    
    # 获取所有参数层的名称
    param_keys = list(task_vectors[0].vector.keys())
    
    # 定义一个变量来缓存性能损失(L_entropy)。因为计算它很耗时，我们不需要每轮都计算。
    cached_l_entropy = torch.tensor(0.0, device=device)

    # --- 5. 核心训练循环：学习最佳合并掩码 ---
    for epoch in range(EPOCHS):
        task_mask_generator.train() # 设置为训练模式
        
        # --- 初始化当前轮次的损失项 ---
        total_mask_sum = 0      # 用于计算稀疏度
        total_mask_numel = 0    # 用于计算稀疏度
        l_overlap_raw = torch.tensor(0.0, device=device) # 重叠惩罚
        merged_vector_dict = OrderedDict() # 存储当前轮次合并后的向量

        # 步骤 5.1: 遍历模型的每一层参数，生成掩码，计算惩罚项，并合并向量
        for key in param_keys:
            # a. 将所有任务在当前层的向量堆叠成一个张量
            tv_slice = torch.stack([tv.vector[key] for tv in task_vectors]).to(device)
            # b. 为当前层生成一个二元掩码
            mask_slice = task_mask_generator.get_mask_for_key(key, temperature=GUMBEL_TEMPERATURE)
            
            # c. 累计计算稀疏度惩罚项 L_sparsity
            #    稀疏度 = (所有掩码中1的总数) / (所有掩码中元素总数)
            total_mask_sum += mask_slice.sum()
            total_mask_numel += mask_slice.numel()
            
            # d. 累计计算重叠度惩罚项 L_overlap
            #    对于每个参数，计算有多少个任务选择了它 (sum_per_param)
            #    如果一个参数被 k>1 个任务选择，我们增加 (k^2 - k) 的惩罚。
            sum_per_param = mask_slice.sum(dim=0)
            l_overlap_raw += (torch.pow(sum_per_param, 2) - sum_per_param).sum()
            
            # e. 应用掩码并合并
            #    将任务向量与掩码相乘（为0的部分被清零），然后在任务维度上求和，得到合并后的向量层
            masked_tv_slice = tv_slice * mask_slice
            merged_slice = masked_tv_slice.sum(dim=0)
            merged_vector_dict[key] = merged_slice.cpu()

        # 计算平均稀疏度
        l_sparsity_mean = total_mask_sum / total_mask_numel
        
        # 步骤 5.2: 定期更新性能损失 L_entropy (耗时操作)
        # 我们假设性能损失在一个小区间内变化不大，所以每5轮才重新计算一次，以节省时间。
        if epoch % 5 == 0:
            print(f"--- [Epoch {epoch+1}] 正在重新计算性能损失(L_entropy)... ---")
            # a. 根据当前轮次生成的掩码，创建一个临时的合并任务向量
            merged_task_vector = TaskVector(vector=merged_vector_dict)
            # b. 将这个向量应用到预训练模型上，生成一个临时的合并模型
            merged_model = merged_task_vector.apply_to(pretrained_model_obj, scaling_coef=SCALING_COEF)
           
            # c. 在所有验证集上计算这个临时模型的平均损失
            total_entropy_loss = 0.0
            for val_dataset in vision_datasets:
                total_entropy_loss += calculate_validation_loss(
                    merged_model, processor, val_dataset, sample_ratio=0.1, max_samples=500
                )
            # d. 更新缓存的 l_entropy 值
            cached_l_entropy = torch.tensor(total_entropy_loss / len(vision_datasets), device=device)
            print(f"--- L_entropy 更新为: {cached_l_entropy.item():.4f} ---")
     
        # 步骤 5.3: 计算总损失并执行反向传播
        # 总损失 = 性能损失 + λ_sparsity * 稀疏度惩罚 + λ_overlap * 重叠度惩罚
        # 我们使用当前轮次的稀疏度和重叠度，以及缓存的性能损失来计算总损失。
        total_loss = cached_l_entropy + LAMBDA_SPARSITY * l_sparsity_mean + LAMBDA_OVERLAP * l_overlap_raw
        
        # 标准的PyTorch优化步骤
        optimizer.zero_grad()   # 清空上一轮的梯度
        total_loss.backward()   # 反向传播，计算梯度
        optimizer.step()        # 更新掩码生成器(task_mask_generator)中的 'alphas' 参数
        
        print(f"Epoch {epoch+1}/{EPOCHS} | 总损失: {total_loss.item():.4f} | "
            f"性能损失(L_entropy_cached): {cached_l_entropy.item():.4f} | 稀疏度(L_sparsity): {l_sparsity_mean.item():.4f} | "
            f"重叠惩罚(L_overlap_raw): {l_overlap_raw.item():.4f}")


    # --- 6. 训练结束后，生成并评估最终模型 ---
    print("\n--- 掩码优化完成，生成并评估最终合并模型 ---")
    task_mask_generator.eval() # 设置为评估模式
    final_merged_vector_dict = OrderedDict()
    with torch.no_grad(): # 关闭梯度计算
        for key in param_keys:
            tv_slice = torch.stack([tv.vector[key] for tv in task_vectors]).to(device)
            # 使用一个非常低的温度来调用 get_mask_for_key，这会使 Gumbel-Softmax 的输出非常接近确定的 argmax，
            # 从而得到一个基于学习到的 alphas 的最终二元掩码。
            final_mask_slice = task_mask_generator.get_mask_for_key(key, temperature=0.01)
            masked_tv_slice = tv_slice * final_mask_slice
            final_merged_vector_dict[key] = masked_tv_slice.sum(dim=0).cpu()

    # 使用最终的掩码创建最终的合并向量和合并模型
    final_merged_task_vector = TaskVector(vector=final_merged_vector_dict)
    final_merged_model = final_merged_task_vector.apply_to(pretrained_model_obj, scaling_coef=SCALING_COEF)
    print("已成功生成最终合并模型。")

    # --- 7. 在所有任务的测试集上评估最终模型的性能 ---
    print("\n--- 开始在8个视觉任务上评估【基于可学习掩码合并后】模型的性能 ---")
    total_acc = 0.0
    for task, dataset in zip(vision_tasks, vision_datasets):
        print(f"\n正在评估任务: {task.upper()}")
        accuracy = evaluate_vision_classification(
            model=final_merged_model, processor=processor, dataset=dataset
        )
        accuracy_percent = accuracy.item() * 100
        total_acc += accuracy_percent
        print(f"任务 '{task}' 的准确率: {accuracy_percent:.2f}%")

    print("\n\n--- 所有任务评估完成 ---")
    print("基于可学习掩码的合并模型在各个测试集上的准确率总结:")
    print("------------------------------------")
    print(f"平均准确率 ： {total_acc / len(vision_tasks):.2f}%")
    print("------------------------------------")


if __name__ == '__main__':
    main()