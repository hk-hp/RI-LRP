import torch
import torch.nn as nn
from transformers import LlamaForCausalLM

# 存储捕获的数据
captured = {
    'input': None,
    'output': None,
    'grad_input': None,  # 对输入的梯度
    'grad_output': None, # 对输出的梯度
}

def create_pre_hook(indices_to_replace, replacement_values=None):
    """创建带参数的 forward_pre_hook"""
    
    def forward_pre_hook(module, args):
        # args[0] 是 hidden_states
        hidden_states = args[0]
        
        # 创建副本以便修改
        modified_states = hidden_states.clone()
        
        for index, item in enumerate(indices_to_replace[0]):
            if item == -1:
                modified_states[0, index] = 0
        
        # 返回新的args
        return (modified_states,) + args[1:]
    
    return forward_pre_hook

def forward_hook(module, args, output):
    """前向传播后：捕获输出"""
    captured['output'] = output.detach()
    return output

def backward_hook(module, grad_input, grad_output):
    """反向传播：捕获梯度"""
    # grad_input 是对模块输入的梯度
    # grad_output 是对模块输出的梯度
    captured['grad_input'] = grad_input[0].detach() if grad_input else None
    captured['grad_output'] = grad_output[0].detach() if grad_output else None
    return grad_input  # 返回None或修改后的梯度