import torch
from copy import deepcopy
from collections import OrderedDict

class TaskVector:
    def __init__(self, pretrained_checkpoint=None, finetuned_checkpoint=None, vector=None):
        """
        Initializes a TaskVector. Can be initialized from checkpoints or a direct vector.

        Args:
            pretrained_checkpoint (str, nn.Module, or state_dict): Path, model object, or state_dict for the pretrained model.
            finetuned_checkpoint (str, nn.Module, or state_dict): Path, model object, or state_dict for the finetuned model.
            vector (dict, optional): A dictionary representing the task vector. If provided, checkpoints are ignored.
        """
        if vector is not None:
            self.vector = vector
            return

        # --- 健壮地处理预训练模型输入 ---
        if isinstance(pretrained_checkpoint, str):
            # 1. 输入是文件路径
            # 添加 weights_only=False 以兼容旧的保存格式
            loaded_obj = torch.load(pretrained_checkpoint, map_location="cpu", weights_only=False)
            if isinstance(loaded_obj, (dict, OrderedDict)):
                self.pretrained_state_dict = loaded_obj
            else:
                self.pretrained_state_dict = loaded_obj.state_dict()
        elif isinstance(pretrained_checkpoint, (dict, OrderedDict)):
            # 2. 输入已经是 state_dict
            self.pretrained_state_dict = pretrained_checkpoint
        else:
            # 3. 输入是 nn.Module 对象
            self.pretrained_state_dict = pretrained_checkpoint.state_dict()

        # --- 健壮地处理微调模型输入 ---
        if isinstance(finetuned_checkpoint, str):
            # 1. 输入是文件路径
            # 添加 weights_only=False 以兼容旧的保存格式 (这是修复错误的关键)
            loaded_obj = torch.load(finetuned_checkpoint, map_location="cpu", weights_only=False)
            if isinstance(loaded_obj, (dict, OrderedDict)):
                self.finetuned_state_dict = loaded_obj
            else:
                self.finetuned_state_dict = loaded_obj.state_dict()
        elif isinstance(finetuned_checkpoint, (dict, OrderedDict)):
            # 2. 输入已经是 state_dict
            self.finetuned_state_dict = finetuned_checkpoint
        else:
            # 3. 输入是 nn.Module 对象
            self.finetuned_state_dict = finetuned_checkpoint.state_dict()

        # --- 计算任务向量 ---
        self.vector = {
            k: self.finetuned_state_dict[k].to(self.pretrained_state_dict[k].device) - self.pretrained_state_dict[k]
            for k in self.pretrained_state_dict.keys()
            if k in self.finetuned_state_dict
        }

    def __add__(self, other):
        """Add two task vectors."""
        new_vector = {k: self.vector[k] + other.vector[k] for k in self.vector.keys()}
        return TaskVector(vector=new_vector)

    def apply_to(self, pretrained_model, scaling_coef=1.0):
        """
        Applies the task vector to a given model.
        Args:
            pretrained_model: A PyTorch model object.
            scaling_coef: A float scaling coefficient.
        Returns:
            A new model with the task vector applied.
        """
        # Create a new model instance to avoid modifying the original
        new_model = deepcopy(pretrained_model)
        
        # Get the state dictionary of the pretrained model
        pretrained_state_dict = new_model.state_dict()
        
        # Apply the task vector
        for key, value in self.vector.items():
            if key in pretrained_state_dict:
                pretrained_state_dict[key] += scaling_coef * value.to(pretrained_state_dict[key].device)
        
        # Load the updated state dictionary into the new model
        new_model.load_state_dict(pretrained_state_dict)
        return new_model