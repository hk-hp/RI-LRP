import torch
import torch.fx
from torch.autograd import Function
import torch.nn.functional as F
from typing import Optional, Callable

from llama_engine import USE_COMPEN
is_debug = False
layer = 32

####################
### Sanity Check ###
####################

CONSERVATION_CHECK_FLAG = [False]

def conservation_check_wrap(func):
    #TODO: bug in add2_fn
    """
    Decorator to enable or disable the sanity check for LRP operations, i.e. testing if the LRP conservation property holds for all operations excluding bias terms.
    If the sanity check is enabled, the relevance is distributed uniformly to the input tensors, else the relevance is returned as computed by the function.
    This check is useful to verify if the operations used in the model are all LRP-compatible.
    """
    def wrapped(ctx, *out_relevance):

        inp_relevance = func(ctx, *out_relevance)

        if CONSERVATION_CHECK_FLAG[0]:

            out_rel_sum = sum(r.float().sum() for r in out_relevance if r is not None)
            inp_elements = sum(r.numel() for r in inp_relevance if r is not None)
            inp_rel_mean = out_rel_sum/inp_elements

            if torch.isnan(inp_rel_mean).any():
                raise ValueError(f"NaN at {func}")
            
            inp_relevance = tuple(torch.full(r.shape, inp_rel_mean).to(r.device) if r is not None else None for r in inp_relevance)


        return inp_relevance
        
    return wrapped

#####################
### LRP FUNCTIONS ###
#####################
@torch.fx.wrap
def add3(input_a, input_b, inplace=False, epsilon=1e-8):
    """
    For ResNet
    Standard Epsilon-LRP rule for elementwise addition (along all dimensions) of two tensors according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    return add3_tensors_fn.apply(input_a, input_b, inplace, epsilon)


@torch.fx.wrap
def add_custom(input_a, input_b, id = "", inplace=False, epsilon=1e-8):

    return add_custom_fn.apply(input_a, input_b, id, inplace, epsilon)

@torch.fx.wrap
def add2(input_a, input_b, inplace=False, epsilon=1e-8):
    """
    Standard Epsilon-LRP rule for elementwise addition (along all dimensions) of two tensors according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    return add2_tensors_fn.apply(input_a, input_b, inplace, epsilon)


@torch.fx.wrap
def add_custom(input_a, input_b, id = "", inplace=False, epsilon=1e-8):

    return add_custom_fn.apply(input_a, input_b, id, inplace, epsilon)



@torch.fx.wrap
def softmax(input, dim, dtype=None, temperature=1.0, inplace=False):
    """
    Computes Relevance using Deep Taylor Decomposition at x (with bias) according to Proposition 3.1 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the softmax function
    dtype: torch.dtype
        Convert the input to this dtype before applying the softmax function
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """
    # return softmax_fn_buchong.apply(input, dim, dtype, temperature, inplace)
    return softmax_fn_orgin.apply(input, dim, dtype, temperature, inplace)

@torch.fx.wrap
def linear_epsilon(input, weight, bias=None, epsilon=1e-6):
    """
    Standard Epsilon-LRP rule for nn.functional.linear according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'
    or Equation 16 of the paper:
    On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    bias: torch.Tensor
        The bias tensor
    epsilon: float
        Small value to stabilize the denominator
    """
    return linear_epsilon_fn.apply(input, weight, bias, epsilon)

@torch.fx.wrap
def matmul(input_a, input_b, inplace=False, epsilon=1e-8):
    """
    Computes relevance by sequential application of the epsilon- and uniform-LRP rule according to Proposition 3.3 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    return matmul_fn.apply(input_a, input_b, inplace, epsilon)

@torch.fx.wrap
def rms_norm_identity(hidden_states, weight, variance_epsilon):
    """
    Computes relevance for the LlamaRMSNorm layer according to Proposition 3.4 and Equation 9 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Since we apply the identity rule also to weight * hidden_states.to(input_dtype), we can apply the identity rule to the whole layer, i.e.
    distributing the relevance 100% to the input.

    Parameters:
    -----------
    hidden_states: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    variance_epsilon: float
        Small value to stabilize the denominator
    """
    return rms_norm_identity_fn.apply(hidden_states, weight, variance_epsilon)

@torch.fx.wrap
def mul2(input_a, input_b, inplace=False):
    """
    Uniform LRP rule for elementwise multiplication (along all dimensions) of two tensors according to Proposition 3.2 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    If one of the inputs is a constant or does not require gradients, the relevance is distributed 100% to the other input.

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """
    return mul2_fn.apply(input_a, input_b, inplace)



@torch.fx.wrap
def mulCustom(input_a, input_b, inplace=False):
    """
    Uniform LRP rule for elementwise multiplication (along all dimensions) of two tensors according to Proposition 3.2 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    If one of the inputs is a constant or does not require gradients, the relevance is distributed 100% to the other input.

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """
    return mulCustom_fn.apply(input_a, input_b, inplace)



@torch.fx.wrap
def mulPos(input_a, input_b, inplace=False):
    '''
    used for propogating positional relevance
    '''
    return mulPos_fn.apply(input_a, input_b, inplace)


@torch.fx.wrap
def mean(x, dim, keep_dim, epsilon=1e-6):
    """
    Epsilon LRP rule for the mean operation.

    Parameters:
    -----------
    x: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the mean function
    keep_dim: bool
        Whether to keep the dimension after applying the mean function
    epsilon: float
        Small value to stabilize the denominator
    """
    
    return mean_fn.apply(x, dim, keep_dim, epsilon)

@torch.fx.wrap
def layer_norm(hidden_states, weight, bias, variance_epsilon):
    """
    A mixture of identity and epsilon rules for standard nn.LayerNorm operations:
    Idenitiy rule for element-wise (y * weight) because single input single output. Identity rule on 1/std because of Proposition 3.4 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'. 
    (x - mean) is a linear operation, so we apply the epsilon rule on it.

    To implement this, we do a trick: We differentiate the whole layer, while detaching the std operation from the graph.
    This is then equivalent to all the rules discussed above! This is slightly faster than implementing everything in pure lxt.
    See _layer_norm_slower for the pure lxt implementation.

    Parameters:
    -----------
    hidden_states: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    variance_epsilon: float
        Small value to stabilize the denominator
    """

    return layer_norm_grad_fn.apply(hidden_states, weight, bias, variance_epsilon)

@torch.fx.wrap
def _layer_norm_slower(hidden_states, weight, bias, variance_epsilon):
    """
    A mixture of identity and epsilon rules for standard nn.LayerNorm operations:
    Idenitiy rule for element-wise (y * weight) because single input single output. Identity rule on 1/std because of Proposition 3.4 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'. 
    (x - mean) is a linear operation, so we apply the epsilon rule on it.

    This implementation is slower than the layer_norm function because it is implemented in pure lxt instead of using torch.autograd.

    Parameters:
    -----------
    hidden_states: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    variance_epsilon: float
        Small value to stabilize the denominator
    """

    
    x_mean = mean(hidden_states, -1, keep_dim=True)

    # no relevance will flow through std because we detach!
    var = ((hidden_states - x_mean) ** 2).mean(dim=-1, keepdim=True)
    std = (var + variance_epsilon).sqrt().detach()
    
    y = add2(hidden_states, mul2(x_mean, -1))
    # mul2 is identity if the second input does not require gradients
    y = mul2(y, 1/std)
    y = mul2(y, weight)
    y = add2(y, bias)

    return y


@torch.fx.wrap
def normalize(input, p= 2.0, dim= 1, eps= 1e-12, out=None):
    """
    Applies the identity rule on the torch.nn.functional.normalize operation according to Proposition 3.4 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'


    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    p: float
        The power for the norm computation
    dim: int
        The dimension to apply the normalization
    eps: float
        Small value to stabilize the denominator
    """

    assert out is None, "out parameter is not supported"
    
    return normalize_identity_fn.apply(input, p, dim, eps)

###############################
### AUTOGRAD IMPLEMENTATION ###
###############################

def _stabilize(input, epsilon=1e-6, inplace=False):
    """
    Stabilize the input by adding a small value to it
    """
    if inplace:
        return input.add_(epsilon)
    else:
        return input + epsilon
    

class softmax_fn_orgin(Function):
    """
    Computes Relevance using Deep Taylor Decomposition at x (with bias) according to Proposition 3.1 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the softmax function
    dtype: torch.dtype
        Convert the input to this dtype before applying the softmax function
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):

        if dtype is not None:
            inputs = inputs.to(dtype)

        inputs = inputs / temperature
    
        outputs = F.softmax(inputs, dim=dim, dtype=dtype)

        ctx.save_for_backward(inputs, outputs)
        ctx.inplace = inplace

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):
        
        inputs, output = ctx.saved_tensors

        # replace all -inf (coming from attention masks) with 0 for numerical stability
        # breakpoint()
        inputs = torch.where(torch.isneginf(inputs), torch.tensor(0).to(inputs), inputs)

        

        if ctx.inplace:
            relevance = (out_relevance[0].sub_(output.mul_(out_relevance[0].sum(-1, keepdim=True)))).mul_(inputs)
        else:
            # relevance = inputs * (out_relevance[0] - output * out_relevance[0].sum(-1, keepdim=True))
            relevance = torch.abs(inputs) * (out_relevance[0] - output * out_relevance[0].sum(-1, keepdim=True))
        
        if is_debug:
            # breakpoint() 
            print('==============Softmax==============')  
            print("Input: ", out_relevance[0].sum().item())
            print("Output: ", relevance.sum().item())
        
        return (relevance, None, None, None, None)

class softmax_fn_buchong(Function):
    """
    Computes Relevance using Deep Taylor Decomposition at x (with bias) according to Proposition 3.1 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the softmax function
    dtype: torch.dtype
        Convert the input to this dtype before applying the softmax function
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):

        if dtype is not None:
            inputs = inputs.to(dtype)

        inputs = inputs / temperature
    
        outputs = F.softmax(inputs, dim=dim, dtype=dtype)

        ctx.save_for_backward(inputs, outputs)
        ctx.inplace = inplace

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):
        
        inputs, output = ctx.saved_tensors

        # replace all -inf (coming from attention masks) with 0 for numerical stability
        # breakpoint()
        inputs = torch.where(torch.isneginf(inputs), torch.tensor(0).to(inputs), inputs)

        sum_R = out_relevance[0].sum(-1, keepdim=True)

        # inputs_abs = torch.abs(inputs) 
        inputs_abs = inputs

        if ctx.inplace:
            main = (out_relevance[0].sub_(output.mul_(out_relevance[0].sum(-1, keepdim=True)))).mul_(inputs)
        else:
            main = inputs_abs * (out_relevance[0] - output * sum_R)
            # main = output - output * inputs_abs * (output * out_relevance[0]).sum(-1, keepdim=True)
        
        ratio = inputs_abs / _stabilize(inputs_abs.sum(-1, keepdim=True))
        compensate = ratio * (sum_R - (inputs_abs * out_relevance[0]).sum(-1, keepdim=True) + sum_R * (output * inputs_abs).sum(-1, keepdim=True))
        # relevance = main + compensate
        relevance = main
        # relevance = torch.abs(main)
        # breakpoint()
        """global USE_COMPEN
        print(USE_COMPEN)
        if USE_COMPEN:
            ratio = inputs / _stabilize(inputs.sum(-1, keepdim=True))
            compensate = ratio * (sum_R - (inputs * out_relevance[0]).sum(-1, keepdim=True) + sum_R * (output * inputs).sum(-1, keepdim=True))
            relevance = main + compensate
        else:
            relevance = main"""
        
        if is_debug:
            print('==============Softmax==============')  
            global layer
            layer -= 1
            print("Layer: ", layer)
            print("Input: ", out_relevance[0].sum().item())
            print("Output: ", relevance.sum().item())
            print("main: ", main.sum().item())
            print("compensate: ", compensate.sum().item())
            print("atten: ", torch.mean(output[0, 0, -1, 0]))
            print("in_rel0: ", torch.mean(out_relevance[0][0, 0, -1, 0]))
            print("out_rel0: ", torch.mean(relevance[0, 0, -1, 0]))
            # print(torch.max(main))
            # print(torch.max(compensate))
        
        return (relevance, None, None, None, None)

class softmax_fn_radio_old(Function):
    """
    Computes Relevance using Deep Taylor Decomposition at x (with bias) according to Proposition 3.1 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the softmax function
    dtype: torch.dtype
        Convert the input to this dtype before applying the softmax function
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):

        if dtype is not None:
            inputs = inputs.to(dtype)

        inputs = inputs / temperature
    
        outputs = F.softmax(inputs, dim=dim, dtype=dtype)

        ctx.save_for_backward(inputs, outputs)
        ctx.inplace = inplace
        ctx.dim = dim

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):
        
        inputs, output = ctx.saved_tensors
        dim = ctx.dim

        # replace all -inf (coming from attention masks) with 0 for numerical stability
        inputs = torch.where(torch.isneginf(inputs), torch.tensor(0).to(inputs), inputs)
        
        # Handle 4D input: [1, 32, 512, 512] -> apply softmax on last dimension (dim=-1)
        # For 4D tensors, we need to process the last two dimensions
        original_shape = inputs.shape
        batch_mode = inputs.dim() == 4  # [1, 32, 512, 512]
        
        if batch_mode:
            # Reshape to [batch_size * seq_len, K, K] for processing
            # Here K = 512 (last dimension)
            inputs_flat = inputs.reshape(-1, inputs.shape[-1])  # [1*32*512, 512]
            output_flat = output.reshape(-1, output.shape[-1])
            relevance_flat = out_relevance[0].reshape(-1, out_relevance[0].shape[-1])
        else:
            inputs_flat = inputs
            output_flat = output
            relevance_flat = out_relevance[0]
        
        # Compute sum of relevance for each sample
        sum_R = relevance_flat.sum(-1, keepdim=True)  # [N, 1] where N = batch_size * seq_len
        
        # Calculate main term: logits * (relevance - softmax * sum_R)
        if ctx.inplace:
            main = (relevance_flat.sub_(output_flat.mul_(sum_R))).mul_(inputs_flat)
        else:
            main = inputs_flat * (relevance_flat - output_flat * sum_R)
        
        # Compute Jacobian matrix using analytic formula
        # Jacobian = diag(softmax) - outer(softmax, softmax)
        # Shape: [N, K, K]
        K = output_flat.shape[-1]
        
        # Create diagonal matrix: [N, K, K]
        diag_s = torch.diag_embed(output_flat)  # [N, K, K]
        
        # Create outer product: [N, K, K]
        outer_s = torch.bmm(output_flat.unsqueeze(2), output_flat.unsqueeze(1))  # [N, K, 1] * [N, 1, K] = [N, K, K]
        
        Jacobian = diag_s - outer_s  # [N, K, K]
        
        # Calculate component and radio
        # component = logits * Jacobian
        inputs_expanded = inputs_flat.unsqueeze(1)  # [N, 1, K]
        component = inputs_expanded * Jacobian  # [N, K, K]
        
        # radio = component / component.sum(-1, keepdim=True)
        # Add small epsilon to avoid division by zero
        component_sum = component.sum(-1, keepdim=True)  # [N, K, 1]

        radio = component / _stabilize(component_sum)  # [N, K, K]
        
        # Calculate A = (1 - logits + (softmax * logits).sum()) * relevance
        # Shape: [N, K]
        softmax_logits_sum = (output_flat * inputs_flat).sum(-1, keepdim=True)  # [N, 1]
        sum_compensation = (1 - inputs_flat + softmax_logits_sum) * relevance_flat  # [N, K]
        
        # Calculate compensation: A @ radio
        # A: [N, K], radio: [N, K, K] -> compensation: [N, K]
        sum_compensation = sum_compensation.unsqueeze(1)  # [N, 1, K]
        compensation = torch.bmm(sum_compensation, radio.transpose(1, 2)).squeeze(1)  # [N, K] = ([N,1,K] @ [N,K,K]) = [N,1,K] -> [N,K]
        
        # Final relevance
        relevance = main + compensation
        
        # Reshape back to original shape if needed
        if batch_mode:
            relevance = relevance.reshape(original_shape)
        
        return (relevance, None, None, None, None)

class softmax_fn_radio(Function):
    """
    Computes Relevance using Deep Taylor Decomposition at x (with bias) according to Proposition 3.1 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the softmax function
    dtype: torch.dtype
        Convert the input to this dtype before applying the softmax function
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):

        if dtype is not None:
            inputs = inputs.to(dtype)

        inputs = inputs / temperature
    
        outputs = F.softmax(inputs, dim=dim, dtype=dtype)

        ctx.save_for_backward(inputs, outputs)
        ctx.inplace = inplace
        ctx.dim = dim

        return outputs

    @staticmethod
    @conservation_check_wrap  
    def backward(ctx, *out_relevance):
        
        inputs, output = ctx.saved_tensors
        dim = ctx.dim

        # replace all -inf (coming from attention masks) with 0 for numerical stability
        inputs = torch.where(torch.isneginf(inputs), torch.tensor(0).to(inputs), inputs)
        
        # Handle 4D input: [1, 32, 512, 512] -> apply softmax on last dimension (dim=-1)
        original_shape = inputs.shape
        batch_mode = inputs.dim() == 4  # [1, 32, 512, 512]
        
        if batch_mode:
            # Reshape to [N, K] where N = batch_size * seq_len, K = 512
            N = inputs.shape[0] * inputs.shape[1] * inputs.shape[2]  # 1*32*512 = 16384
            K = inputs.shape[-1]  # 512
            
            inputs_flat = inputs.reshape(N, K)
            output_flat = output.reshape(N, K)
            relevance_flat = out_relevance[0].reshape(N, K)
            
            # Process in chunks to avoid memory overflow
            # Each chunk will process CHUNK_SIZE positions at a time
            # CHUNK_SIZE = 256  # Adjust this based on available GPU memory

            free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
            CHUNK_SIZE = max(1, min(10000, free_memory // (K * K * 4 * 3)))  # 保守估计
            
            # Initialize result tensor
            relevance_result = torch.zeros_like(inputs_flat)
            
            for start_idx in range(0, N, CHUNK_SIZE):
                end_idx = min(start_idx + CHUNK_SIZE, N)
                
                # Get current chunk
                inputs_chunk = inputs_flat[start_idx:end_idx]  # [chunk_size, K]
                output_chunk = output_flat[start_idx:end_idx]  # [chunk_size, K]
                relevance_chunk = relevance_flat[start_idx:end_idx]  # [chunk_size, K]
                
                chunk_size = end_idx - start_idx
                
                # Compute sum of relevance for current chunk
                sum_R_chunk = relevance_chunk.sum(-1, keepdim=True)  # [chunk_size, 1]
                
                # Calculate main term
                if ctx.inplace:
                    main_chunk = (relevance_chunk.sub_(output_chunk.mul_(sum_R_chunk))).mul_(inputs_chunk)
                else:
                    main_chunk = inputs_chunk * (relevance_chunk - output_chunk * sum_R_chunk)
                
                # Compute Jacobian for current chunk
                # Jacobian = diag(softmax) - outer(softmax, softmax)
                # Shape: [chunk_size, K, K]
                
                # Create diagonal matrix: [chunk_size, K, K]
                diag_s_chunk = torch.diag_embed(output_chunk)  # [chunk_size, K, K]
                
                # Create outer product: [chunk_size, K, K]
                outer_s_chunk = torch.bmm(output_chunk.unsqueeze(2), output_chunk.unsqueeze(1))
                
                Jacobian_chunk = diag_s_chunk - outer_s_chunk  # [chunk_size, K, K]
                
                # Calculate component and radio
                inputs_expanded_chunk = inputs_chunk.unsqueeze(1)  # [chunk_size, 1, K]
                component_chunk = inputs_expanded_chunk * Jacobian_chunk  # [chunk_size, K, K]
                
                # radio = component / component.sum(-1, keepdim=True)
                component_sum_chunk = component_chunk.sum(-1, keepdim=True)  # [chunk_size, K, 1]
                radio_chunk = component_chunk / _stabilize(component_sum_chunk)  # [chunk_size, K, K]
                
                # Calculate A = (1 - logits + (softmax * logits).sum()) * relevance
                softmax_logits_sum_chunk = (output_chunk * inputs_chunk).sum(-1, keepdim=True)  # [chunk_size, 1]
                A_chunk = (1 - inputs_chunk + softmax_logits_sum_chunk) * relevance_chunk  # [chunk_size, K]
                
                # Calculate compensation: A @ radio
                A_expanded_chunk = A_chunk.unsqueeze(1)  # [chunk_size, 1, K]
                compensation_chunk = torch.bmm(A_expanded_chunk, radio_chunk).squeeze(1)  # [chunk_size, K]
                
                # Final relevance for chunk
                relevance_result[start_idx:end_idx] = main_chunk + compensation_chunk
                
                # Optional: clear intermediate tensors to free memory
                del diag_s_chunk, outer_s_chunk, Jacobian_chunk, component_chunk
                del component_sum_chunk, radio_chunk, A_chunk, compensation_chunk
                
                # Force garbage collection if needed
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Reshape back to original shape
            relevance = relevance_result.reshape(original_shape)
            
        else:
            # Handle non-batch mode (2D input)
            # ... (original 2D processing code here)
            pass

        if is_debug:
            print('==============Softmax==============')  
            global layer
            layer -= 1
            print("Layer: ", layer)
            print("Input: ", out_relevance[0].sum().item())
            print("Output: ", relevance.sum().item())
        
        
        return (relevance, None, None, None, None)

class IntegratedLRP(Function):
    """
    基于积分梯度思想的集成LRP（Integrated LRP）
    在多个steps上对LRP值进行积分，获得更稳定的归因结果
    
    参数：
    -----------
    steps: int
        积分的步数
    baseline: Optional[torch.Tensor]
        基线输入（默认为零张量）
    method: str
        积分方法：'riemann'（黎曼积分）或 'trapezoidal'（梯形积分）
    """
    
    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False,
                steps: int = 5, baseline: Optional[torch.Tensor] = None,
                method: str = 'trapezoidal'):
        
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        # 设置基线
        if baseline is None:
            baseline = torch.zeros_like(inputs)
        else:
            baseline = baseline.to(inputs.device)
        
        # 保存参数用于backward
        ctx.dim = dim
        ctx.temperature = temperature
        ctx.steps = steps
        ctx.method = method
        ctx.save_for_backward(inputs, baseline)
        
        # 前向传播
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim, dtype=dtype)
        
        return outputs
    
    @staticmethod
    def backward(ctx, *out_relevance):
        inputs, baseline = ctx.saved_tensors
        dim = ctx.dim
        temperature = ctx.temperature
        steps = ctx.steps
        method = ctx.method
        
        # 计算积分梯度
        integrated_relevance = IntegratedLRP._compute_integrated_relevance(
            inputs, baseline, out_relevance[0], dim, temperature, steps, method
        ) / steps
        
        return (integrated_relevance, None, None, None, None, None, None)
    
    @staticmethod
    def _compute_integrated_relevance(inputs, baseline, relevance_out, 
                                      dim, temperature, steps, method):
        """
        计算集成LRP值
        """
        # 生成积分路径上的点
        alphas = torch.linspace(0, 1, steps + 1, device=inputs.device)
        
        integrated_relevance = torch.zeros_like(inputs)
        
        for i in range(steps):
            # 当前步的alpha值
            alpha_start = alphas[i]
            alpha_end = alphas[i + 1]
            
            # 计算路径上的点
            if method == 'trapezoidal':
                # 梯形法：使用两端点的平均值
                point_start = baseline + alpha_start * (inputs - baseline)
                point_end = baseline + alpha_end * (inputs - baseline)
                
                # 计算两端点的LRP
                lrp_start = IntegratedLRP._single_step_lrp(
                    point_start, relevance_out, dim, temperature
                )
                lrp_end = IntegratedLRP._single_step_lrp(
                    point_end, relevance_out, dim, temperature
                )
                
                # 梯形积分
                step_relevance = (lrp_start + lrp_end) / 2
                
            elif method == 'riemann' :  # 'riemann' - 黎曼积分
                # 使用中点
                alpha_mid = (alpha_start + alpha_end) / 2
                point_mid = baseline + alpha_mid * (inputs - baseline)
                
                step_relevance = IntegratedLRP._single_step_lrp(
                    point_mid, relevance_out, dim, temperature
                )
            else: # 按十的倍数采样
                base_value = 10
                point_start = inputs / (base_value ** i)
                point_end = inputs / (base_value ** (-i))
                # 计算两端点的LRP
                lrp_start = IntegratedLRP._single_step_lrp(
                    point_start, relevance_out, dim, temperature
                )
                lrp_end = IntegratedLRP._single_step_lrp(
                    point_end, relevance_out, dim, temperature
                )
                
                # 梯形积分
                step_relevance = (lrp_start + lrp_end) / 2
            
            # 累加积分
            integrated_relevance += step_relevance * (alpha_end - alpha_start)
            # integrated_relevance += step_relevance
        
        return integrated_relevance
    
    @staticmethod
    def _single_step_lrp(point, relevance_out, dim, temperature):
        """
        计算单步LRP（使用原始的softmax_fn_orgin逻辑）
        """
        # 缩放输入
        point_scaled = point / temperature
        
        # 计算softmax输出
        output = F.softmax(point_scaled, dim=dim)
        
        # 计算LRP（使用与原始方法相同的公式）
        relevance = point * (relevance_out - output * relevance_out.sum(-1, keepdim=True))
        
        return relevance

class MultiStepLRP:
    """
    多步LRP积分计算器
    
    支持多种积分策略：
    1. 均匀采样积分
    2. 自适应采样积分
    3. 高斯求积
    """
    
    def __init__(self, steps: int = 50, integration_method: str = 'gauss_legendre'):
        """
        参数：
        -----------
        steps: int
            积分步数
        integration_method: str
            积分方法：'uniform', 'gauss_legendre', 'adaptive'
        """
        self.steps = steps
        self.integration_method = integration_method
        
    def compute(self, inputs, relevance_out, dim=-1, temperature=1.0, 
                baseline: Optional[torch.Tensor] = None):
        """
        计算集成LRP
        
        参数：
        -----------
        inputs: torch.Tensor
            输入张量
        relevance_out: torch.Tensor
            输出相关性
        dim: int
            softmax维度
        temperature: float
            温度参数
        baseline: Optional[torch.Tensor]
            基线（默认为零）
        
        返回：
        --------
        torch.Tensor: 集成后的LRP值
        """
        if baseline is None:
            baseline = torch.zeros_like(inputs)
        
        if self.integration_method == 'uniform':
            return self._uniform_integration(inputs, relevance_out, dim, temperature, baseline)
        elif self.integration_method == 'gauss_legendre':
            return self._gauss_legendre_integration(inputs, relevance_out, dim, temperature, baseline)
        elif self.integration_method == 'adaptive':
            return self._adaptive_integration(inputs, relevance_out, dim, temperature, baseline)
        else:
            raise ValueError(f"Unknown integration method: {self.integration_method}")
    
    def _uniform_integration(self, inputs, relevance_out, dim, temperature, baseline):
        """均匀采样积分"""
        alphas = torch.linspace(0, 1, self.steps + 1, device=inputs.device)
        integrated_relevance = torch.zeros_like(inputs)
        
        for i in range(self.steps):
            alpha = (alphas[i] + alphas[i + 1]) / 2  # 中点
            point = baseline + alpha * (inputs - baseline)
            
            # 计算当前点的LRP
            point_scaled = point / temperature
            output = F.softmax(point_scaled, dim=dim)
            lrp_value = point * (relevance_out - output * relevance_out.sum(-1, keepdim=True))
            
            integrated_relevance += lrp_value / self.steps
        
        return integrated_relevance
    
    def _gauss_legendre_integration(self, inputs, relevance_out, dim, temperature, baseline):
        """高斯-勒让德求积法（更高精度）"""
        # 获取高斯-勒让德节点和权重（这里简化实现，实际应使用预计算值）
        nodes, weights = self._get_gauss_legendre_nodes_weights(self.steps)
        nodes = torch.tensor(nodes, device=inputs.device, dtype=inputs.dtype)
        weights = torch.tensor(weights, device=inputs.device, dtype=inputs.dtype)
        
        # 将节点从[-1, 1]映射到[0, 1]
        alphas = (nodes + 1) / 2
        weights = weights / 2  # 调整权重
        
        integrated_relevance = torch.zeros_like(inputs)
        
        for alpha, weight in zip(alphas, weights):
            point = baseline + alpha * (inputs - baseline)
            
            point_scaled = point / temperature
            output = F.softmax(point_scaled, dim=dim)
            lrp_value = point * (relevance_out - output * relevance_out.sum(-1, keepdim=True))
            
            integrated_relevance += lrp_value * weight
        
        return integrated_relevance
    
    def _adaptive_integration(self, inputs, relevance_out, dim, temperature, baseline, 
                              tolerance: float = 1e-4):
        """自适应辛普森积分"""
        def f(alpha):
            point = baseline + alpha * (inputs - baseline)
            point_scaled = point / temperature
            output = F.softmax(point_scaled, dim=dim)
            return point * (relevance_out - output * relevance_out.sum(-1, keepdim=True))
        
        return self._adaptive_simpson(f, 0, 1, tolerance)
    
    def _adaptive_simpson(self, f, a, b, tol):
        """自适应辛普森积分递归实现"""
        m = (a + b) / 2
        fa = f(a)
        fb = f(b)
        fm = f(m)
        
        S = (b - a) / 6 * (fa + 4*fm + fb)
        S_left = (m - a) / 6 * (fa + 4*f((a + m)/2) + fm)
        S_right = (b - m) / 6 * (fm + 4*f((m + b)/2) + fb)
        
        if torch.abs(S_left + S_right - S) < 15 * tol:
            return S_left + S_right + (S_left + S_right - S) / 15
        else:
            return (self._adaptive_simpson(f, a, m, tol/2) + 
                    self._adaptive_simpson(f, m, b, tol/2))
    
    def _get_gauss_legendre_nodes_weights(self, n):
        """
        获取高斯-勒让德节点和权重
        这里提供n=2,3,4的简化版本，实际应用可使用numpy.polynomial.legendre.leggauss
        """
        # 简化的节点和权重（n=4）
        nodes = [-0.8611363115940526, -0.33998104358485626,
                  0.33998104358485626, 0.8611363115940526]
        weights = [0.3478548451374538, 0.6521451548625461,
                   0.6521451548625461, 0.3478548451374538]
        return nodes[:n], weights[:n]


class VarianceAwareIntegratedLRP:
    """
    考虑方差的集成LRP，提供不确定性估计
    """
    
    @staticmethod
    def compute_with_uncertainty(inputs, relevance_out, dim=-1, temperature=1.0,
                                 steps=50, n_samples=10):
        """
        计算带不确定性估计的集成LRP
        
        返回：
        --------
        mean_relevance: torch.Tensor
            平均LRP值
        std_relevance: torch.Tensor
            LRP标准差（不确定性）
        """
        all_relevances = []
        
        for _ in range(n_samples):
            # 使用随机采样路径
            alphas = torch.rand(steps, device=inputs.device)
            alphas = torch.sort(alphas)[0]
            
            integrated = torch.zeros_like(inputs)
            
            for alpha in alphas:
                point = alpha * inputs  # 使用零基线
                point_scaled = point / temperature
                output = F.softmax(point_scaled, dim=dim)
                lrp_value = point * (relevance_out - output * relevance_out.sum(-1, keepdim=True))
                integrated += lrp_value / steps
            
            all_relevances.append(integrated)
        
        # 计算统计量
        all_relevances = torch.stack(all_relevances)
        mean_relevance = all_relevances.mean(dim=0)
        std_relevance = all_relevances.std(dim=0)
        
        return mean_relevance, std_relevance


class softmax_fn_vec(Function):
    """Vectorized version with path integration"""
    
    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False, 
                ):
        
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        inputs = inputs / temperature
        outputs = F.softmax(inputs, dim=dim, dtype=dtype)
        
        ctx.save_for_backward(inputs, outputs)
        ctx.dim = dim
        ctx.inplace = inplace
        ctx.n_steps = 10
        ctx.temperature = temperature
        ctx.baseline_type = 'uniform'
        
        return outputs
    
    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):
        
        inputs, output = ctx.saved_tensors
        dim = ctx.dim
        n_steps = ctx.n_steps
        inplace = ctx.inplace
        temperature = ctx.temperature
        baseline_type = ctx.baseline_type
        
        # Handle -inf
        inputs = torch.where(torch.isneginf(inputs), torch.tensor(0.0).to(inputs), inputs)
        
        # Baseline
        if baseline_type == 'uniform':
            baseline = torch.ones_like(inputs) * inputs.mean(dim=dim, keepdim=True)
        elif baseline_type == 'zero':
            baseline = torch.zeros_like(inputs)
        else:
            baseline = torch.full_like(inputs, inputs.min())
        
        # Vectorize over alpha steps
        alphas = torch.linspace(0, 1, n_steps, device=inputs.device)
        
        # Create all interpolated points: [n_steps, batch_size, ...]
        # Reshape for broadcasting
        alpha_view = alphas.view(-1, *([1] * (inputs.dim() - 1)))
        x_alphas = baseline + alpha_view * (inputs - baseline)  # [n_steps, ..., n_classes]
        
        # Flatten for softmax computation
        original_shape = x_alphas.shape
        x_alphas_flat = x_alphas.reshape(-1, x_alphas.shape[-1])
        
        # Compute softmax for all alphas in parallel
        softmax_all = F.softmax(x_alphas_flat / temperature, dim=-1)
        softmax_all = softmax_all.reshape(*original_shape)
        
        # Compute LRP-z+ redistribution for all alphas at once
        positive_inputs = torch.clamp(x_alphas, min=0)  # [n_steps, ..., n_classes]
        z_plus = positive_inputs.sum(dim=-1, keepdim=True) + 1e-9  # [n_steps, ..., 1]
        
        # out_relevance broadcasted to all steps
        out_R = out_relevance[0].unsqueeze(0)  # [1, ..., n_classes]
        sum_R = out_R.sum(dim=-1, keepdim=True)  # [1, ..., 1]
        
        # LRP redistribution at each alpha
        local_relevance = positive_inputs * (out_R * sum_R) / z_plus  # [n_steps, ..., n_classes]
        
        # Integrate over alpha (trapezoidal rule)
        # First and last have weight 1/2, others weight 1
        weights = torch.ones(n_steps, device=inputs.device)
        weights[0] = 0.5
        weights[-1] = 0.5
        weights = weights / n_steps
        
        # Weighted sum
        weight_view = weights.view(-1, *([1] * (local_relevance.dim() - 1)))
        relevance = (local_relevance * weight_view).sum(dim=0)
        
        # Ensure conservation
        current_sum = relevance.sum(dim=-1, keepdim=True)
        target_sum = out_relevance[0].sum(dim=-1, keepdim=True)
        relevance = relevance * (target_sum / (current_sum + 1e-9))
        
        # Final cleanup
        relevance = torch.clamp(relevance, min=0)
        
        if inplace:
            relevance = relevance.to(out_relevance[0].device)
            out_relevance[0].copy_(relevance)
            return (out_relevance[0], None, None, None, None, None, None)
        
        return (relevance, None, None, None, None, None, None)

class softmax_fn_second(Function):
    """
    二阶补偿 Softmax LRP：
    - 一阶项：AttnLRP 原始公式
    - 二阶项：对角 Hessian 补偿（缓解饱和时梯度消失）
    
    R_i = x_i (R_i - s_i * sum_R) + 0.5 * H_ii * x_i^2 * (sum_R) / (1 + var(s))
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5, 
                use_second_order=True, gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.use_second_order = use_second_order
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        use_second_order = True
        gamma = ctx.gamma
        temperature = ctx.temperature
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled), 
                                   torch.tensor(0.0, device=inputs_scaled.device), 
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        if not use_second_order:
            result = first_order
        else:
            # ========== 二阶补偿项 ==========
            # Hessian 对角元: H_ii = s_i * (1 - s_i) * (1 - 2 * s_i)
            hessian_diag = outputs * (1 - outputs) * (1 - 2 * outputs)
            
            # 方差归一化因子
            var_s = outputs.var(dim=dim, keepdim=True, unbiased=False)
            norm_factor = 1.0 / (1.0 + var_s + 1e-8)
            
            # 二阶贡献: 0.5 * gamma * H_ii * x_i^2 * sum_R * norm_factor
            second_order = 0.5 * gamma * hessian_diag * (inputs_scaled ** 2) * sum_relevance * norm_factor
            
            result = first_order + second_order
        
        # ========== 符号校正（可选） ==========
        # 防止 relevance 符号与输出 relevance 完全相反
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)  # 只修正负符号情况
        
        result = result * (1 - sign_correction) + result.abs() * sign_correction
        # 数值稳定性：裁剪 inf/nan
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

        # breakpoint()
        
        if inplace:
            # inplace 模式需要特殊处理
            return (result, None, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None, None)

class softmax_fn_second_close(Function):
    """
    闭合形式的二阶 Softmax LRP（完全向量化，O(n) 显存，O(n) 时间）
    
    包含：
    - 一阶项：AttnLRP 原始公式
    - 二阶项：基于闭合公式的 Hessian 补偿
    
    公式推导参考：
    T_i = R_i s_i x_i - S_R x_i + s_i M_1 (2 S_R - R_i) - s_i M_2
    second_order = 0.5 * gamma * T_i * sum_R / (1 + Var(s))
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                gamma=0.5, use_second_order=True, inplace=False):
        """
        Args:
            inputs: 输入 logits
            dim: softmax 的维度
            dtype: 数据类型
            temperature: 温度参数（>1 缓解饱和）
            gamma: 二阶项强度系数
            use_second_order: 是否使用二阶补偿
            inplace: 是否原地操作
        """
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        ctx.use_second_order = use_second_order
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma=0.5
        use_second_order = ctx.use_second_order
        temperature = ctx.temperature  # noqa: F841 (保留以备后续使用)
        
        # 处理 -inf（来自 attention mask）
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        if not use_second_order:
            result = first_order
        else:
            # ========== 二阶项（闭合公式） ==========
            s = outputs
            x = inputs_scaled
            R = relevance
            sum_R = sum_relevance
            
            # 计算公共量
            S_R = (R * s).sum(dim=dim, keepdim=True)      # (..., 1)
            M_1 = (s * x).sum(dim=dim, keepdim=True)      # (..., 1)
            M_2 = (R * s * x).sum(dim=dim, keepdim=True)  # (..., 1)
            
            # 方差归一化因子
            var_s = s.var(dim=dim, keepdim=True, unbiased=False)
            norm_factor = 1.0 / (1.0 + var_s + 1e-8)
            
            # 闭合公式 T_i
            # T_i = R_i s_i x_i - S_R x_i + s_i M_1 (2 S_R - R_i) - s_i M_2
            T = (R * s) * x - S_R * x + s * M_1 * (2 * S_R - R) - s * M_2
            
            # 二阶贡献
            second_order = 0.5 * gamma * T * sum_R * norm_factor
            
            result = first_order + second_order
        
        # ========== 符号校正（可选，保持数值稳定性） ==========
        # 轻微校正防止符号完全相反
        sign_correction = torch.sign(sum_relevance) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - 0.1 * sign_correction) + result.abs() * 0.1 * sign_correction
        
        # 数值稳定性：裁剪 inf/nan
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        #breakpoint() 
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None, None)

class softmax_fn_second_order_full_hessian_memory_efficient(Function):
    """
    显存优化的完整二阶 Softmax LRP
    逐样本处理，避免大 batch 的 (B, n, n) 矩阵
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma = ctx.gamma
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # 一阶项
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        # 获取维度信息
        original_shape = outputs.shape
        batch_dims = original_shape[:-1]
        n = original_shape[-1]
        
        # 展平 batch 维度
        s_flat = outputs.reshape(-1, n)  # (B, n)
        x_flat = inputs_scaled.reshape(-1, n)  # (B, n)
        R_sum_flat = sum_relevance.reshape(-1, 1)  # (B, 1)
        
        B = s_flat.shape[0]
        device = s_flat.device
        
        # 初始化二阶贡献
        second_order_flat = torch.zeros_like(s_flat)  # (B, n)
        
        # 逐样本处理（避免显存爆炸）
        for b in range(B):
            s_b = s_flat[b]  # (n,)
            x_b = x_flat[b]  # (n,)
            R_sum_b = R_sum_flat[b].item()
            
            if R_sum_b == 0:
                continue
            
            # 单样本方差归一化因子
            var_s = s_b.var() + 1e-8
            norm_factor = 1.0 / (1.0 + var_s)
            
            # 构建 Hessian (n, n) for 每个输出 j
            # 使用矩阵运算加速单样本内的计算
            
            # 预计算 s_i 和 s_k 的扩展
            s_i = s_b.unsqueeze(1)  # (n, 1)
            s_k = s_b.unsqueeze(0)  # (1, n)
            
            # s_i_s_k: (n, n)
            s_i_s_k = s_i * s_k
            
            # 单位矩阵
            I = torch.eye(n, device=device)
            
            # 单样本的 Hessian 贡献（对每个输出 j）
            # 使用闭合公式避免存储所有 j 的 Hessian
            # 
            # 推导：对于输出 j，Hessian 矩阵为：
            # H_j = s_j * [(δ_ij - s_i) * (δ_kj - s_k) - (δ_ik - s_i s_k)]
            #
            # 我们需要计算 sum_j R_j^o * H_j
            
            # 直接计算加权 Hessian 和：W = sum_j R_j^o * H_j
            # 这样可以避免对 j 的循环，同时避免存储所有 Hessian
            
            # 方法：利用线性性质，先计算加权贡献
            # W_ik = sum_j R_j^o * H_j_ik
            
            # 展开公式：
            # W_ik = sum_j R_j^o * s_j * (δ_ij - s_i)(δ_kj - s_k) 
            #        - sum_j R_j^o * s_j * (δ_ik - s_i s_k)
            #
            # = term1_ik - term2_ik
            
            # term2_ik = (δ_ik - s_i s_k) * sum_j R_j^o s_j
            
            # term1_ik = sum_j R_j^o s_j (δ_ij - s_i)(δ_kj - s_k)
            #          = sum_j R_j^o s_j (δ_ij δ_kj - δ_ij s_k - s_i δ_kj + s_i s_k)
            
            # 计算公共量
            R_j_s_j = relevance.reshape(-1, n)[b] * s_b  # (n,)
            sum_R_s = R_j_s_j.sum()  # 标量
            
            # term2 矩阵: (n, n)
            # term2_ik = (δ_ik - s_i s_k) * sum_R_s
            term2 = (I - s_i_s_k) * sum_R_s
            
            # term1 矩阵
            # term1_ik = sum_j R_j_s_j * (δ_ij δ_kj - δ_ij s_k - s_i δ_kj + s_i s_k)
            #          = sum_j R_j_s_j * (δ_ij δ_kj) 
            #            - s_k * sum_j R_j_s_j * δ_ij
            #            - s_i * sum_j R_j_s_j * δ_kj
            #            + s_i s_k * sum_j R_j_s_j
            
            # 第一项：sum_j R_j_s_j * δ_ij δ_kj，非零仅当 i=j=k
            # 即对角线上为 R_j_s_j，其他地方为 0
            term1_diag = torch.diag(R_j_s_j)  # (n, n)
            
            # 第二项：- s_k * (sum_j R_j_s_j δ_ij) = -s_k * R_i_s_i
            # 外积形式: - (R_j_s_j 向量) 与 s_k 的外积
            term1_cross1 = -torch.outer(R_j_s_j, s_b)  # (n, n)
            
            # 第三项：- s_i * (sum_j R_j_s_j δ_kj) = -s_i * R_k_s_k
            # 与 term1_cross1 对称
            term1_cross2 = -torch.outer(s_b, R_j_s_j)  # (n, n)
            
            # 第四项：+ s_i s_k * sum_R_s
            term1_cross3 = s_i_s_k * sum_R_s
            
            # 合并 term1
            term1 = term1_diag + term1_cross1 + term1_cross2 + term1_cross3
            
            # 加权 Hessian 和
            W = term1 - term2  # (n, n)
            
            # 现在计算 relevance 分配
            # 二次型贡献: 0.5 * gamma * (x^T W x) 按 uniform rule 分配
            # 每个 i 获得: 0.5 * gamma * (x_i * sum_k W_ik * x_k)
            
            # 计算对每个 i 的贡献
            # sum_k W_ik * x_k
            W_x = torch.mv(W, x_b)  # (n,)
            
            # 每个 i 的贡献
            per_i_contrib = 0.5 * gamma * x_b * W_x * R_sum_b * norm_factor
            
            # 减去对角项重复计算（如果需要更精确）
            # 对角项已经在上面包含了，不需要额外处理
            
            second_order_flat[b] = per_i_contrib
        
        result = first_order + second_order_flat.reshape(original_shape)
        
        # 符号校正
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - 0.1 * sign_correction) + result.abs() * 0.1 * sign_correction
        
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_second_order_full_hessian_vectorized(Function):
    """
    向量化完整二阶 Softmax LRP（显式计算完整 Hessian 矩阵）
    使用 torch.einsum 加速，但仍为 O(n²) 复杂度
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma = ctx.gamma
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # 一阶项
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        # 获取维度信息
        original_shape = outputs.shape
        batch_dims = original_shape[:-1]
        n = original_shape[-1]
        
        # 展平 batch 维度
        s = outputs.reshape(-1, n)  # (B, n)
        x = inputs_scaled.reshape(-1, n)  # (B, n)
        R_sum = sum_relevance.reshape(-1, 1)  # (B, 1)
        
        B = s.shape[0]
        device = s.device
        
        # 单位矩阵 (n, n)
        I = torch.eye(n, device=device)
        
        # 方差归一化因子
        var_s = s.var(dim=1, keepdim=True)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)  # (B, 1)
        
        # 扩展维度用于批量计算
        # s: (B, n) -> (B, n, 1) 和 (B, 1, n)
        s_i = s.unsqueeze(2)  # (B, n, 1)
        s_k = s.unsqueeze(1)  # (B, 1, n)
        
        # 扩展 x: (B, n) -> (B, n, 1) 和 (B, 1, n)
        x_i = x.unsqueeze(2)  # (B, n, 1)
        x_k = x.unsqueeze(1)  # (B, 1, n)
        
        # 初始化二阶贡献
        second_order = torch.zeros_like(s)  # (B, n)
        
        # 对每个输出 j 计算（无法完全向量化，因为 delta_ij 依赖 j）
        # 但可以对 j 进行循环，内部使用向量化
        for j in range(n):
            s_j = s[:, j].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
            
            # 创建 delta_ij: (B, n, 1) 在第 j 位置为 1
            delta_ij = torch.zeros(B, n, 1, device=device)
            delta_ij[:, j, 0] = 1.0
            
            # 创建 delta_kj: (B, 1, n) 在第 j 位置为 1
            delta_kj = torch.zeros(B, 1, n, device=device)
            delta_kj[:, 0, j] = 1.0
            
            # delta_ik: (B, n, n) 对角线为 1
            delta_ik = I.unsqueeze(0).expand(B, -1, -1)  # (B, n, n)
            
            # 计算 Hessian: (B, n, n) for output j
            # term1 = s_j * (δ_ij - s_i) * (δ_kj - s_k)
            term1 = s_j * (delta_ij - s_i) * (delta_kj - s_k)  # (B, n, n)
            
            # term2 = s_j * (δ_ik - s_i s_k)
            s_i_s_k = s_i * s_k  # (B, n, n)
            term2 = s_j * (delta_ik - s_i_s_k)  # (B, n, n)
            
            H = term1 - term2  # (B, n, n)
            
            # 计算二次型贡献，并按 uniform rule 分配
            # 对角项: H_ii * x_i^2 (全部给 i)
            diag_contrib = 0.5 * gamma * H.diagonal(dim1=1, dim2=2) * (x_i.squeeze(-1) ** 2)  # (B, n)
            
            # 交叉项: 对于每个 (i, k) with i != k, H_ik * x_i * x_k 平分给 i 和 k
            # 我们可以用矩阵运算计算每个 i 收到的交叉项总和
            
            # 创建掩码，排除对角元
            mask = 1 - torch.eye(n, device=device).unsqueeze(0)  # (1, n, n)
            H_off_diag = H * mask  # (B, n, n)
            
            # 交叉项矩阵: C_ik = H_ik * x_i * x_k (B, n, n)
            cross_matrix = H_off_diag * (x_i * x_k)  # (B, n, n)
            
            # uniform rule: 每个交叉项 C_ik 平均分给 i 和 k
            # 所以 i 收到的贡献 = 0.5 * sum_k H_ik * x_i * x_k
            # 由于 C_ik 是对称的，计算 sum over k 即可
            cross_contrib = 0.5 * gamma * cross_matrix.sum(dim=2)  # (B, n)
            
            # 加到二阶贡献中
            second_order += (diag_contrib + cross_contrib) * R_sum * norm_factor
        
        result = first_order + second_order.reshape(original_shape)
        
        # 符号校正
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - 0.1 * sign_correction) + result.abs() * 0.1 * sign_correction
        
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_second_order_vectorized(Function):
    """
    完全向量化的二阶 Softmax LRP（无循环）
    
    使用闭合形式公式避免 O(n²) 的 Hessian 循环：
    
    R_i = x_i (R_i^o - s_i * sum_R) 
          + 0.5 * γ * [s_i (1 - s_i)(1 - 2s_i) * x_i^2 * sum_R * norm_factor]     # 对角项
          + 0.5 * γ * [sum_{k≠i} s_i s_k (2s_i - 1) * x_i x_k * sum_R * norm_factor]  # 交叉项
    
    复杂度：O(n) per batch，完全向量化
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma = ctx.gamma
        
        # 处理 -inf（来自 attention mask）
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        # ========== 二阶项（完全向量化） ==========
        s = outputs
        x = inputs_scaled
        R = relevance
        sum_R = sum_relevance
        
        # 归一化因子（基于输出分布的方差）
        var_s = s.var(dim=dim, keepdim=True, unbiased=False)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)
        
        # ========== 二阶对角项 ==========
        # H_ii = s_i * (1 - s_i) * (1 - 2s_i)
        hessian_diag = s * (1 - s) * (1 - 2 * s)
        diag_contrib = 0.5 * gamma * hessian_diag * (x ** 2) * sum_R * norm_factor
        
        # ========== 二阶交叉项（向量化） ==========
        # 对于 i ≠ k，交叉项 Hessian: H_ik = -s_i s_k (1 - 2s_i)
        # 但需要注意对称性，实际上 H_ik = ∂²s_i/∂x_i∂x_k
        # 
        # 交叉项贡献需要计算 sum_{k≠i} H_ik * x_i * x_k
        # 使用 uniform rule，每个交叉项平分给 i 和 k
        #
        # 推导：
        # 对于输出 i（即 j = i），H_ik = -s_i s_k (1 - 2s_i) for k ≠ i
        # 因此，对于固定的 i，交叉项总和 = ∑_{k≠i} [-s_i s_k (1 - 2s_i)] * x_i * x_k
        #                         = -s_i (1 - 2s_i) * x_i * (∑_{k≠i} s_k x_k)
        #                         = -s_i (1 - 2s_i) * x_i * (∑_k s_k x_k - s_i x_i)
        
        # 计算 ∑_k s_k x_k
        weighted_sum = (s * x).sum(dim=dim, keepdim=True)  # (B, 1)
        
        # 对所有 i 计算交叉项贡献（来自所有输出 j 的聚合）
        # 由于 Hessian 对于不同输出 j 不同，需要更完整的推导
        
        # 完整闭合形式（无循环）：
        # ∑_j H_{ik}^{(j)} R_j^o = s_i (δ_{ik} - s_k) [R_i^o - ∑_j s_j R_j^o] 
        #                          + s_i s_k [∑_j s_j R_j^o - R_k^o]
        #
        # 因此，对于输入 i，其收到的二阶 relevance 为：
        # R_i^{(2)} = 0.5 * γ * ∑_k [∑_j H_{ik}^{(j)} R_j^o] * x_i x_k * norm_factor
        
        # 计算 ∑_j s_j R_j^o
        s_R_sum = (s * R).sum(dim=dim, keepdim=True)  # (B, 1)
        
        # 计算两个关键量
        term1 = s * (R - s_R_sum)  # (B, n)
        term2 = s * (s_R_sum - R)  # (B, n)
        
        # 构建矩阵形式的贡献
        # 对于每个 i，需要 sum over k
        # 使用公式：∑_k [s_i (δ_{ik} - s_k) * term1_i + s_i s_k * term2_k] * x_i x_k
        
        # 展开：
        # = s_i x_i * [∑_k (δ_{ik} - s_k) * term1_i * x_k + ∑_k s_k * term2_k * x_k]
        # = s_i x_i * [term1_i * x_i - term1_i * ∑_k s_k x_k + ∑_k s_k term2_k x_k]
        
        # 预计算公共项
        s_x = (s * x).sum(dim=dim, keepdim=True)  # (B, 1) = ∑_k s_k x_k
        s_term2_x = (s * term2 * x).sum(dim=dim, keepdim=True)  # (B, 1) = ∑_k s_k * term2_k * x_k
        
        # 向量化计算每个 i 的交叉项贡献
        cross_contrib_raw = s * x * (term1 * x - term1 * s_x + s_term2_x)  # (B, n)
        
        # 减去 i = k 的对角项（因为在原始公式中交叉项排除对角线）
        # 对角项已经在 diag_contrib 中处理
        diag_cross = s * x * (term1 * x)  # 这是 i = k 时 term1_i * x_i^2 的部分
        cross_contrib = cross_contrib_raw - diag_cross
        
        # 应用 gamma 和归一化因子
        cross_contrib = 0.5 * gamma * cross_contrib * sum_R * norm_factor
        
        # ========== 合并所有项 ==========
        result = first_order + diag_contrib + cross_contrib
        
        # ========== 符号校正（可选） ==========
        sign_correction = torch.sign(sum_relevance) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - 0.1 * sign_correction) + result.abs() * 0.1 * sign_correction
        
        # 数值稳定性
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_seconde_full(Function):
    """
    完整二阶 Softmax LRP（包含对角项 + 交叉项）
    
    包含：
    - 一阶项：AttnLRP 原始公式
    - 二阶对角项：H_ii * x_i^2（使用 uniform rule 分配）
    - 二阶交叉项：H_ik * x_i * x_k（使用 uniform rule 分配，等分给 i 和 k）
    
    公式：
    R_i = x_i (R_i - s_i * sum_R)                                    # 一阶
         + 0.5 * H_ii * x_i^2 * sum_R * norm_factor                  # 二阶对角
         + 0.5 * sum_{k≠i} H_ik * x_i * x_k * sum_R * norm_factor    # 二阶交叉（均匀分配）
    
    其中交叉项的 0.5 因子来自 uniform rule：x_i * x_k 的贡献平分给 i 和 k
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                use_full_second_order=True, gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.use_full_second_order = use_full_second_order
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        use_full_second_order = ctx.use_full_second_order
        gamma = ctx.gamma
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.tensor(0.0, device=inputs_scaled.device),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        n = inputs_scaled.shape[dim]
        
        # 计算 softmax 值
        s = outputs
        
        # ========== 二阶对角项 ==========
        # H_ii = s_i * (1 - s_i) * (1 - 2 * s_i)
        hessian_diag = s * (1 - s) * (1 - 2 * s)
        
        # ========== 二阶交叉项 ==========
        # H_ik = s_i * (1 - s_i) * (1 - 2 * s_i) for i=k 已处理
        # 对于 i ≠ k: H_ik = -s_i * s_k * (1 - 2 * s_i)  ??? 
        # 正确的完整 Hessian 公式：
        # H_ik = s_i * (δ_ik - s_k) * (1 - s_i - s_k)  ???
        #
        # 标准 softmax Hessian 公式：
        # ∂²s_j/∂x_i∂x_k = s_j * (δ_ij - s_i) * (δ_kj - s_k) - s_j * (δ_ik - s_i s_k)
        #
        # 当 j = i 且 i ≠ k 时：
        # H_ik = s_i * (1 - s_i) * (-s_k) - s_i * (0 - s_i s_k)
        #      = -s_i s_k (1 - s_i) + s_i^2 s_k
        #      = -s_i s_k (1 - s_i - s_i)
        #      = -s_i s_k (1 - 2s_i)
        #
        # 当 i = k 时，退化为对角项
        
        # 为了高效计算，使用广播
        # s shape: (batch, n) 或 (batch, heads, seq_q, seq_k)
        # 需要扩展到 (batch, n, n) 维度
        
        # 获取原始形状
        original_shape = s.shape
        batch_dims = original_shape[:-1]
        n_classes = original_shape[-1]
        
        # 扩展维度用于计算 Hessian 矩阵
        # s_i: (..., n, 1)
        s_i = s.unsqueeze(-1)
        # s_k: (..., 1, n)
        s_k = s.unsqueeze(-2)
        
        # 单位矩阵
        device = s.device
        I = torch.eye(n_classes, device=device)
        # 广播到 batch 维度
        I = I.view(*([1] * len(batch_dims)), n_classes, n_classes)
        
        # 计算完整 Hessian 矩阵 (..., n, n)
        # H[i,k] = s_i * (δ_ik - s_k) * (1 - s_i - s_k)  # 另一种等价形式
        # 使用标准公式: H_ik = s_i * ((δ_ik - s_k) * (δ_ij - s_i) - (δ_ik - s_i s_k))
        # 这里 j = i 表示对输出 i 的 Hessian
        
        # 简化：使用公式 H_ik = s_i * (δ_ik - s_k) * (1 - s_i) - s_i * (δ_ik - s_i s_k)
        # 当 i=k 时: H_ii = s_i * (1 - s_i) * (1 - s_i) - s_i * (1 - s_i^2)
        #               = s_i(1-s_i)^2 - s_i(1-s_i^2) = s_i(1-s_i)[(1-s_i) - (1+s_i)]
        #               = s_i(1-s_i)(-2s_i) = -2s_i^2(1-s_i)  # 符号检查
        
        # 更可靠的实现：显式计算贡献的 relevance，避免 Hessian 显式构造
        
        # 方法：直接计算交叉项贡献
        # 对于每个输出 j，交叉项 x_i * x_k 的贡献需要分配给 i 和 k
        # 每个交叉项贡献 relevance: C_ik = H_ik * x_i * x_k * sum_R * norm_factor / 2
        # 然后分给 i: R_i += C_ik, 分给 k: R_k += C_ik
        
        # 由于 n 可能很大（词汇表大小），完整 O(n²) 计算不可行
        # 因此使用对角近似 + 迹近似
        
        # 这里实现一个高效的近似：使用对角项 + 平均场交叉项
        # 交叉项总贡献约为: sum_{i≠k} H_ik * x_i * x_k ≈ -s * (1 - s) * (x - mean(x))^2
        
        # 方差归一化因子
        var_s = s.var(dim=dim, keepdim=True, unbiased=False)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)
        
        # 对角项贡献
        diag_contrib = 0.5 * gamma * hessian_diag * (inputs_scaled ** 2) * sum_relevance * norm_factor
        
        # 交叉项近似（使用平均场）
        # 计算输入的偏差
        x = inputs_scaled
        x_mean = x.mean(dim=dim, keepdim=True)
        x_dev = x - x_mean
        
        # 交叉项的迹近似
        # sum_{i≠k} H_ik * x_i * x_k ≈ -s * (1 - s) * variance(x)
        cross_approx = -gamma * s * (1 - s) * x_dev.var(dim=dim, keepdim=True, unbiased=False) * sum_relevance * norm_factor
        
        # 交叉项需要分配给输入 i 和 k，每项分一半
        # 近似下，每个位置 i 获得的交叉项贡献约为 cross_approx / n
        cross_contrib = cross_approx / n_classes
        
        result = first_order + diag_contrib + cross_contrib
        
        # ========== 符号校正 ==========
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - sign_correction) + result.abs() * sign_correction
        
        # 数值稳定性
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            return (result, None, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None, None)

class softmax_fn_best(Function):
    """
    高效二阶 Softmax LRP（对角近似 + 迹估计）
    
    使用以下近似：
    - 对角项：精确计算
    - 交叉项：使用迹近似，避免 O(n²) 复杂度
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                gamma=0.5, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = gamma
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)

        # count = torch.sum(outputs > 0.99).item()
        # print(count)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma = 0.5

        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # 一阶项
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        # 二阶项（对角 + 迹近似）
        s = outputs
        x = inputs_scaled
        
        # 归一化因子
        var_s = s.var(dim=dim, keepdim=True, unbiased=False)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)
        # norm_factor = torch.clamp(1.0 / (1.0 + var_s), max=1e6)
        
        # 对角 Hessian
        hessian_diag = s * (1 - s) * (1 - 2 * s)
        diag_contrib = 0.5 * gamma * hessian_diag * (x ** 2) * sum_relevance * norm_factor
        
        # 交叉项迹近似（均匀分配）
        # 原理：∑_{i≠k} H_ik * x_i * x_k ≈ -∑_i s_i(1-s_i) * (x_i - μ)^2
        x_mean = x.mean(dim=dim, keepdim=True)
        x_var = ((x - x_mean) ** 2).mean(dim=dim, keepdim=True)
        
        # 交叉项总贡献
        cross_total = -gamma * (s * (1 - s)).mean(dim=dim, keepdim=True) * x_var * sum_relevance * norm_factor
        
        # 均匀分配交叉项给所有位置
        n = s.shape[dim]
        cross_contrib = cross_total / n
        
        # confidence = torch.abs(s - 1.0/n)  # 与均匀分布的差异
        # weight = confidence / (confidence.sum(dim=dim, keepdim=True) + 1e-8)
        # cross_contrib = cross_total * weight
        
        # result = first_order + diag_contrib       # aba
        # result = first_order                      # aba2
        result = first_order + diag_contrib + cross_contrib
        
        # breakpoint()
        # 符号校正
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)
        result = result * (1 - 0.1 * sign_correction) + result.abs() * 0.1 * sign_correction
        
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_adaptive(Function):
    """
    自适应 Softmax LRP：
    - 饱和检测：动态切换一阶/二阶
    - 符号裁剪：防止 relevance 符号异常
    - 温度自适应：根据饱和度调整
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=None, 
                saturation_threshold=0.95, adaptive_temp=True, inplace=False):
        
        saturation_threshold = 0.9
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        # 自适应温度：根据最大 logit 自动调整
        if adaptive_temp and temperature is None:
            max_logit = inputs.max(dim=dim, keepdim=True)[0]
            # 温度 = max(1.0, max_logit / 5.0)  # 经验公式
            temperature = torch.clamp(max_logit / 5.0, min=1.0, max=5.0)
            temperature = temperature.mean().item()
        elif temperature is None:
            temperature = 1.0
        
        ctx.temperature = temperature
        ctx.saturation_threshold = saturation_threshold
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        # 检测饱和程度
        max_prob = outputs.max(dim=dim, keepdim=True)[0]
        is_saturated = (max_prob > saturation_threshold).float()
        ctx.is_saturated = is_saturated
        
        ctx.save_for_backward(inputs_scaled, outputs, is_saturated)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs, is_saturated = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        saturation_threshold = ctx.saturation_threshold
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled), 
                                   torch.tensor(0.0, device=inputs_scaled.device), 
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        # ========== 二阶补偿（仅在饱和时使用） ==========
        # 计算二阶项
        hessian_diag = outputs * (1 - outputs) * (1 - 2 * outputs)
        var_s = outputs.var(dim=dim, keepdim=True, unbiased=False)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)
        
        # gamma 根据饱和程度动态调整
        gamma = 0.5 * is_saturated
        
        second_order = 0.5 * gamma * hessian_diag * (inputs_scaled ** 2) * sum_relevance * norm_factor
        
        result = first_order + second_order
        
        # ========== 符号校正（可选） ==========
        # 防止 relevance 符号与输出 relevance 完全相反
        # sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        # sign_correction = torch.clamp(sign_correction, min=0.0)  # 只修正负符号情况
        
        # result = result * (1 - sign_correction) + result.abs() * sign_correction
        
        # 数值稳定性
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_third(Function):
    """
    三阶 Softmax LRP（带三阶补偿项）
    
    包含：
    - 一阶项：AttnLRP 原始公式
    - 二阶项：对角 Hessian 补偿
    - 三阶项：三阶导数补偿（更高阶近似，缓解饱和）
    
    公式：
    R_i = x_i (R_i - s_i * sum_R)                                    # 一阶
         + 0.5 * H_ii * x_i^2 * sum_R * norm_factor                  # 二阶
         + (1/6) * T_iii * x_i^3 * sum_R * norm_factor_third         # 三阶
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=None,
                saturation_threshold=0.95, adaptive_temp=True,
                use_second_order=True, use_third_order=True,
                gamma_second=0.5, gamma_third=0.3, inplace=False):
        
        saturation_threshold=0.95
        
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        # 自适应温度
        if adaptive_temp and temperature is None:
            max_logit = inputs.max(dim=dim, keepdim=True)[0]
            temperature = torch.clamp(max_logit / 5.0, min=1.0, max=5.0)
            temperature = temperature.mean().item()
        elif temperature is None:
            temperature = 1.0
        
        ctx.temperature = temperature
        ctx.saturation_threshold = saturation_threshold
        ctx.dim = dim
        ctx.inplace = inplace
        ctx.use_second_order = use_second_order
        ctx.use_third_order = use_third_order
        ctx.gamma_second = gamma_second
        ctx.gamma_third = gamma_third
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        # 检测饱和程度
        max_prob = outputs.max(dim=dim, keepdim=True)[0]
        is_saturated = (max_prob > saturation_threshold).float()
        ctx.is_saturated = is_saturated
        
        ctx.save_for_backward(inputs_scaled, outputs, is_saturated)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs, is_saturated = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        use_second_order = True
        use_third_order = True
        gamma_second = 0.5
        gamma_third = 0.3
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.tensor(0.0, device=inputs_scaled.device),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 一阶项 ==========
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        result = first_order
        
        # ========== 二阶补偿 ==========
        if use_second_order:
            # Hessian 对角元: s * (1-s) * (1-2s)
            hessian_diag = outputs * (1 - outputs) * (1 - 2 * outputs)
            
            # 方差归一化
            var_s = outputs.var(dim=dim, keepdim=True, unbiased=False)
            norm_factor_second = 1.0 / (1.0 + var_s + 1e-8)
            
            # 二阶 gamma（饱和时启用）
            gamma_2 = gamma_second * is_saturated
            
            second_order = 0.5 * gamma_2 * hessian_diag * (inputs_scaled ** 2) * sum_relevance * norm_factor_second
            
            result = result + second_order
        
        # ========== 三阶补偿 ==========
        if use_third_order:
            # 三阶导数对角元 T_iii = ∂³s_i/∂x_i³
            # 对于 softmax: T_iii = s * (1-s) * (1 - 6s + 6s²)
            # 推导: T_iii = s - 7s² + 12s³ - 6s⁴ (简化形式)
            s = outputs
            third_diag = s * (1 - s) * (1 - 6 * s + 6 * s * s)
            # 等价形式:
            # third_diag = s - 7*s**2 + 12*s**3 - 6*s**4
            
            # 三阶归一化因子（使用更小的权重，避免过度补偿）
            var_s = outputs.var(dim=dim, keepdim=True, unbiased=False)
            norm_factor_third = 1.0 / (1.0 + var_s + 1e-4)  # 更小的归一化
            
            # 三阶 gamma（饱和时启用，且比二阶小）
            gamma_3 = gamma_third * is_saturated
            
            # 三阶项: (1/6) * T_iii * x_i³ * sum_R * norm_factor
            third_order = (1.0 / 6.0) * gamma_3 * third_diag * (inputs_scaled ** 3) * sum_relevance * norm_factor_third
            
            result = result + third_order
        
        
        # ========== 符号校正（可选） ==========
        # 防止 relevance 符号与输出 relevance 完全相反
        sign_correction = torch.sign(relevance.sum(dim=dim, keepdim=True)) * torch.sign(result)
        sign_correction = torch.clamp(sign_correction, min=0.0)  # 只修正负符号情况
        
        result = result * (1 - sign_correction) + result.abs() * sign_correction
        
        # 数值稳定性
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 可选：裁剪极小值
        # result = torch.where(torch.abs(result) < 1e-8, torch.zeros_like(result), result)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (None, None, None, None, None, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None, None, None, None)

class softmax_fn_share(Function):
    """
    基于份额的 Softmax LRP（与线性层一致）
    
    核心思想：
    1. 输出 s_j 的 relevance 先按照 s_j 本身缩放
    2. 然后只分配给对应的输入 x_j
    3. 分母的影响通过 logits 层的 relevance 传播处理
    
    这确保了与线性层 LRP 的哲学一致：每个输出 relevance 按份额分配给输入
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        ctx.dim = dim
        ctx.inplace = inplace
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        
        # ========== 份额分配 ==========
        # 输出 s_j 的 relevance 按份额分配给对应的输入 x_j
        # 份额就是 s_j 本身（因为 s_j 是概率，衡量了输出 j 的相对重要性）
        
        # 创建对角分配矩阵：只有 i == j 时有非零分配
        # 分配量 = s_j * relevance_j
        
        # 计算每个输入得到的 relevance
        # 对于输入 i，它从输出 i 得到份额：s_i * relevance_i
        result = outputs * relevance  # (..., n)
        
        # 这等价于：
        # R_{x_i} = s_i * R_i^{out}
        
        # 守恒性验证：
        # sum_i R_{x_i} = sum_i s_i * R_i^{out}
        # 由于 sum_i s_i = 1，这不是严格守恒，但差了加权平均
        
        # 可选的守恒性修正：重新缩放
        sum_R_out = relevance.sum(dim=dim, keepdim=True)
        sum_R_in = result.sum(dim=dim, keepdim=True)
        scale = sum_R_out / (sum_R_in + 1e-8)
        result = result * scale
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None)

class softmax_fn_interactive(Function):
    """
    交互感知的 Softmax LRP
    
    显式建模三种交互：
    1. 自贡献：x_j → s_j（正）
    2. 交叉抑制：x_i → s_j, i≠j（负）
    3. 分母均摊：所有输入通过分母影响所有输出
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0,
                alpha=0.7, beta=0.3, inplace=False):
        """
        alpha: 自贡献权重（默认0.7）
        beta: 交互权重（默认0.3）
        """
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        ctx.dim = dim
        ctx.inplace = inplace
        ctx.alpha = alpha
        ctx.beta = beta
        ctx.temperature = temperature
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        alpha = ctx.alpha
        beta = ctx.beta
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_R = relevance.sum(dim=dim, keepdim=True)
        
        # ========== 1. 自贡献（正） ==========
        # 每个输出 j 的 relevance 主要分配给对应的 x_j
        self_contrib = alpha * inputs_scaled * (relevance - outputs * sum_R)
        
        # ========== 2. 交叉抑制（负） ==========
        # 对于每个输出 j，所有 i ≠ j 的输入通过分母产生负贡献
        # 这些负贡献需要分配给 i
        
        # 计算每个输入 i 从所有输出 j ≠ i 接收的负 relevance
        # 公式: x_i * (-s_i) * sum_{j≠i} R_j
        # 但需要适当均摊
        
        # 方法：使用 softmax 概率加权分配负贡献
        neg_contrib = torch.zeros_like(inputs_scaled)
        
        # 对每个输出 j，计算它对所有输入的负影响
        for_j_neg = -outputs * (relevance - outputs * sum_R)  # (..., n)
        
        # 将这些负影响按概率分配给输入
        # 输入 i 收到的负贡献 = s_i * sum_j (负影响_j * 某种权重)
        
        # 简化：负贡献总和按 s_i 比例分配
        total_neg = (for_j_neg * outputs).sum(dim=dim, keepdim=True)  # (..., 1)
        neg_contrib = beta * inputs_scaled * outputs * total_neg / (outputs.mean(dim=dim, keepdim=True) + 1e-8)
        
        # ========== 3. 分母均摊 ==========
        # 分母 Z = sum_k e^{x_k} 是所有输入的共同贡献
        # 这部分 relevance 应该按 e^{x_i} 比例分配给各个输入
        
        exp_x = torch.exp(inputs_scaled - inputs_scaled.max(dim=dim, keepdim=True)[0])
        Z = exp_x.sum(dim=dim, keepdim=True) + 1e-8
        
        # 分母的 relevance 总量
        denominator_R = sum_R * (1 - alpha - beta)  # 剩余部分
        
        # 按指数比例分配
        denom_contrib = (exp_x / Z) * denominator_R
        
        # ========== 合并 ==========
        result = self_contrib + neg_contrib + denom_contrib
        
        # 数值稳定性
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_graph_propagation(Function):
    """
    基于图传播的 Softmax LRP
    
    将 softmax 建模为：
    - 节点：输入 x_i 和输出 s_j
    - 边：x_i → s_j，权重 w_{ij} = s_i s_j (i≠j) 或 s_i(1-s_i) (i=j)
    
    Relevance 沿边传播，完全保留交互信息
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.0, inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        ctx.dim = dim
        ctx.inplace = inplace
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        
        # 处理 -inf
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        n = inputs_scaled.shape[dim]
        
        # 展平 batch 维度
        original_shape = inputs_scaled.shape
        x_flat = inputs_scaled.reshape(-1, n)
        s_flat = outputs.reshape(-1, n)
        R_flat = relevance.reshape(-1, n)
        
        B = x_flat.shape[0]
        result_flat = torch.zeros_like(x_flat)
        
        # 对每个样本构建传播图
        for b in range(B):
            x_b = x_flat[b]
            s_b = s_flat[b]
            R_b = R_flat[b]
            
            # 构建边权重矩阵 W (n x n)
            # W_{ij} = 从输入 i 到输出 j 的 relevance 比例
            
            # 方法1：使用 Hessian 的变体
            # 对于 i = j: 自边权重 = s_i(1-s_i)
            # 对于 i ≠ j: 交叉边权重 = s_i s_j
            
            s_i = s_b.unsqueeze(1)  # (n, 1)
            s_k = s_b.unsqueeze(0)  # (1, n)
            
            # 自边 (i=j)
            self_edges = s_b * (1 - s_b)  # (n,)
            
            # 交叉边 (i≠k)
            cross_edges = s_i * s_k  # (n, n)
            # 对角线设为自边值
            cross_edges = cross_edges - torch.diag(cross_edges.diag()) + torch.diag(self_edges)
            
            # 边权重归一化（使得每个输出节点的入边和为1）
            edge_weights = cross_edges / (cross_edges.sum(dim=0, keepdim=True) + 1e-8)  # (n, n)
            
            # 输出 relevance 沿反向边传播
            # 输出 j 的 relevance 按权重分配给各个输入 i
            R_out = R_b  # (n,)
            
            # 反向传播：R_in_i = sum_j edge_weights[i, j] * R_out_j
            R_in = torch.mv(edge_weights, R_out)  # (n,)
            
            # 乘以输入值（与线性层保持一致）
            R_in = R_in * x_b
            
            result_flat[b] = R_in
        
        result = result_flat.reshape(original_shape)
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None)

class softmax_fn_amplified(Function):
    """
    放大交互的 Softmax LRP
    
    在 AttnLRP 基础上：
    - 当某个 s_i 接近 1 时，放大其他输入的交互贡献
    - 防止交互信号被淹没
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                 inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        ctx.dim = dim
        ctx.inplace = inplace
        ctx.interaction_boost = True
        ctx.temperature = temperature
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        interaction_boost = ctx.interaction_boost
        
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_R = relevance.sum(dim=dim, keepdim=True)
        
        # 基础 AttnLRP
        result = inputs_scaled * (relevance - outputs * sum_R)
        
        if interaction_boost:
            # 交互放大：当某个输出接近 1 时，其他输入的负贡献需要放大
            
            # 检测饱和程度
            max_prob = outputs.max(dim=dim, keepdim=True)[0]
            is_saturated = (max_prob > 0.9).float()
            
            # 计算交互项（AttnLRP 中已经包含，但可能太小）
            # 负贡献部分：-inputs_scaled * outputs * sum_R
            
            # 放大系数：与饱和程度成正比
            boost = 1.0 + 5.0 * is_saturated * (max_prob - 0.9) / 0.1
            
            # 分离正负项
            pos_part = inputs_scaled * relevance  # 自贡献
            neg_part = -inputs_scaled * outputs * sum_R  # 交互抑制
            
            # 只放大负项（交互部分）
            neg_part_boosted = neg_part * boost
            
            result = pos_part + neg_part_boosted
        
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_improved(Function):
    """
    改进的二阶 Softmax LRP：显式计算特征交互
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.gamma = 0.5
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        gamma = ctx.gamma
        
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        sum_relevance = relevance.sum(dim=dim, keepdim=True)
        
        # 一阶项
        first_order = inputs_scaled * (relevance - outputs * sum_relevance)
        
        s = outputs
        x = inputs_scaled
        
        # 归一化因子
        var_s = s.var(dim=dim, keepdim=True, unbiased=False)
        norm_factor = 1.0 / (1.0 + var_s + 1e-8)
        
        # 改进的二阶项：显式计算特征交互
        n = s.shape[dim]
        
        # 方法1：使用 S_R 和 M 的更高阶项
        S_R = (relevance * s).sum(dim=dim, keepdim=True)
        M_1 = (s * x).sum(dim=dim, keepdim=True)
        M_2 = (relevance * s * x).sum(dim=dim, keepdim=True)
        
        # 精确的 T_i（来自闭合公式推导）
        T_exact = (relevance * s) * x - S_R * x + s * M_1 * (2 * S_R - relevance) - s * M_2
        
        # 方法2：添加二阶交叉放大（捕捉组合效应）
        # 计算每个特征的"交互强度"
        x_centered = x - x.mean(dim=dim, keepdim=True)
        interaction_strength = (s * x_centered).sum(dim=dim, keepdim=True)
        
        # 交互放大项：当特征与主导特征同向时放大
        amplified = s * x_centered * interaction_strength
        
        # 合并
        second_order = 0.5 * gamma * (T_exact + 0.3 * amplified) * sum_relevance * norm_factor
        
        result = first_order + second_order
        
        # 后处理：确保正负合理
        result = result * (1 + 0.2 * (s - s.mean(dim=dim, keepdim=True)))
        
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)

class softmax_fn_greedy_inspired(Function):
    """
    贪心算法启发的 Softmax LRP
    
    核心思想：
    1. 计算一阶敏感性（梯度）
    2. 迭代地移除/添加特征，估计交互效应
    3. 用少量迭代（3-5次）近似贪心结果
    """

    @staticmethod
    def forward(ctx, inputs, dim, dtype=None, temperature=1.5,
                inplace=False):
        if dtype is not None:
            inputs = inputs.to(dtype)
        
        ctx.temperature = temperature
        ctx.n_iterations = 3
        ctx.dim = dim
        ctx.inplace = inplace
        
        inputs_scaled = inputs / temperature
        outputs = F.softmax(inputs_scaled, dim=dim)
        
        ctx.save_for_backward(inputs_scaled, outputs)
        
        return outputs

    @staticmethod
    def backward(ctx, *out_relevance):
        inputs_scaled, outputs = ctx.saved_tensors
        dim = ctx.dim
        inplace = ctx.inplace
        n_iterations = ctx.n_iterations
        
        inputs_scaled = torch.where(torch.isneginf(inputs_scaled),
                                   torch.zeros_like(inputs_scaled),
                                   inputs_scaled)
        
        relevance = out_relevance[0]
        
        # 获取维度信息
        original_shape = inputs_scaled.shape
        x_flat = inputs_scaled.reshape(-1, original_shape[-1])
        s_flat = outputs.reshape(-1, original_shape[-1])
        R_flat = relevance.reshape(-1, original_shape[-1])
        
        B = x_flat.shape[0]
        n = x_flat.shape[1]
        result_flat = torch.zeros_like(x_flat)
        
        for b in range(B):
            x_b = x_flat[b]
            s_b = s_flat[b]
            R_b = R_flat[b]
            
            # 目标输出（relevance 最大的输出）
            target_idx = R_b.argmax().item()
            R_target = R_b[target_idx].item()
            
            if R_target == 0:
                continue
            
            # 贪心迭代：逐步移除特征，观察边际贡献
            # 初始化
            remaining_indices = list(range(n))
            selected = []
            marginal_contributions = torch.zeros(n, device=x_flat.device)
            
            # 当前 logits（只包含已选特征）
            current_logits = torch.zeros(n)
            
            for iter in range(min(n_iterations, n)):
                # 计算每个未选特征添加后的边际贡献
                best_gain = -float('inf')
                best_idx = -1
                
                for idx in remaining_indices:
                    # 临时添加此特征
                    temp_logits = current_logits.clone()
                    temp_logits[idx] = x_b[idx]
                    
                    # 计算 softmax 后的目标值变化
                    temp_s = F.softmax(temp_logits, dim=-1)
                    gain = (temp_s[target_idx] - F.softmax(current_logits, dim=-1)[target_idx]) * R_target
                    
                    if gain > best_gain:
                        best_gain = gain
                        best_idx = idx
                
                if best_gain < 0.01 * R_target:  # 停止条件
                    break
                
                # 记录边际贡献
                marginal_contributions[best_idx] = best_gain
                selected.append(best_idx)
                remaining_indices.remove(best_idx)
                current_logits[best_idx] = x_b[best_idx]
            
            # 将边际贡献分配给未被贪心选择的特征（平均分配剩余 relevance）
            remaining_R = R_target - marginal_contributions.sum()
            if remaining_R > 0 and len(remaining_indices) > 0:
                avg_remaining = remaining_R / len(remaining_indices)
                for idx in remaining_indices:
                    marginal_contributions[idx] = avg_remaining
            
            # 乘以输入值（与 LRP 风格一致）
            result_flat[b] = marginal_contributions * x_b
        
        result = result_flat.reshape(original_shape)
        result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        if inplace:
            out_relevance[0].copy_(result)
            return (result, None, None, None, None, None, None)
        
        return (result, None, None, None, None, None, None, None)


class linear_epsilon_fn(Function):
    """
    Standard Epsilon-LRP rule for nn.functional.linear according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'
    or Equation 16 of the paper:
    'On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation'

    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    bias: torch.Tensor
        The bias tensor
    epsilon: float
        Small value to stabilize the denominator
    """

    @staticmethod
    def forward(ctx, inputs, weight, bias=None, epsilon=1e-6):
        
        outputs = F.linear(inputs, weight, bias)
        ctx.save_for_backward(inputs, weight, outputs)
        ctx.epsilon = epsilon
    
        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        inputs, weight, outputs = ctx.saved_tensors
        epsilon = ctx.epsilon

        relevance_norm = out_relevance[0] / _stabilize(outputs, epsilon)

        relevance = torch.matmul(relevance_norm, weight).mul_(inputs)
        
        return (relevance, None, None, None)

class matmul_fn(Function):
    """
    Computes relevance by sequential application of the epsilon- and uniform-LRP rule according to Proposition 3.3 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    
    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False, epsilon=1e-6):
        
        outputs = torch.matmul(input_a, input_b)
        ctx.save_for_backward(input_a, input_b, outputs)
        ctx.inplace, ctx.epsilon = inplace, epsilon

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        input_a, input_b, outputs = ctx.saved_tensors
        inplace, epsilon = ctx.inplace, ctx.epsilon

        if inplace:
            relevance_norm = out_relevance[0].div_(_stabilize(outputs.mul_(2), epsilon, inplace))
        else:
            relevance_norm = out_relevance[0] / _stabilize(outputs * 2, epsilon, inplace)

        relevance_a = torch.matmul(relevance_norm, input_b.transpose(-1, -2)).mul_(input_a)
        relevance_b = torch.matmul(input_a.transpose(-1, -2), relevance_norm).mul_(input_b)

        if is_debug:
            """print("==============Q,K==============")
            AA = relevance_a.sum(-1).sum(1)[0,:5]
            BB = relevance_b.sum(1).sum(1)[0,:5]
            max_logits_AA, max_indices = torch.max(relevance_a.sum(-1).sum(1).abs(), dim=-1)
            max_logits_BB, max_indices = torch.max(relevance_b.sum(1).sum(1).abs(), dim=-1)
            # AA = AA / max_logits_AA[0]
            # BB = BB / max_logits_BB[0]
            print([round(item.item(), 5) for item in AA], relevance_a.sum().item())
            print([round(item.item(), 5) for item in BB], relevance_b.sum().item())

            print(torch.max(relevance_a))
            print(torch.max(relevance_b))
            print(torch.max(relevance_norm))
            max_num = torch.max(relevance_norm)
            max_pos = torch.where(relevance_norm == max_num)"""
            pass
            # print('M_out: ', outputs[max_pos])
            # print('R_in: ', out_relevance[0][max_pos])
            # breakpoint()
        
        """global layer
        if layer == 13:
            # breakpoint()
            A = relevance_norm[0, 16, 10, 66]
            B = out_relevance[0][0, 16, 10, 66]
            C = outputs[0, 16, 10, 66]
            D = input_a[0, 16, 10, 66]
            # E = input_b[max_pos]"""
        
        return (relevance_a, relevance_b, None, None)

class add2_tensors_fn(Function):
    """
    Standard Epsilon-LRP rule for elementwise addition (along all dimensions) of two tensors according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    
    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False, epsilon=1e-6):
    
        outputs = input_a + input_b
        if any([inp.requires_grad for inp in (input_a, input_b)]):
            ctx.save_for_backward(input_a, input_b)
            ctx.epsilon, ctx.inplace = epsilon, inplace

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        #TODO: replace for conservation check with requires grad stuff

        input_a, input_b = ctx.saved_tensors

        if ctx.inplace:
            relevance_norm = out_relevance[0].div_(_stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True))

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm.mul_(input_b)

        else:
            relevance_norm = out_relevance[0] / _stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True)

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm * input_b

        return (relevance_a, relevance_b, None, None)

class add3_tensors_fn(Function):
    """
    Standard Epsilon-LRP rule for elementwise addition (along all dimensions) of two tensors according to the Equation 8 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    epsilon: float
        Small value to stabilize the denominator
    """
    
    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False, epsilon=1e-6):
    
        outputs = input_a + input_b
        if any([inp.requires_grad for inp in (input_a, input_b)]):
            ctx.save_for_backward(input_a, input_b)
            ctx.epsilon, ctx.inplace = epsilon, inplace

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        #TODO: replace for conservation check with requires grad stuff

        input_a, input_b = ctx.saved_tensors

        if ctx.inplace:
            relevance_norm = out_relevance[0].div_(_stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True))

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm.mul_(input_b)

        else:
            relevance_norm = out_relevance[0] / _stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True)

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm * input_b

        if is_debug:
            """print("==============ADD==============")
            AA = relevance_a.sum(-1)[0,:5]
            BB = relevance_b.sum(-1)[0,:5]
            print([round(item.item(), 5) for item in AA], relevance_a.sum().item())
            print([round(item.item(), 5) for item in BB], relevance_b.sum().item())
            print(out_relevance[0][0, 66, 1162])"""
            pass
            # print(input_a[0, 66, 1162])
            # print(input_b[0, 66, 1162])

        max_num = torch.max(relevance_norm) # [0, 66, 1162]
        if max_num >= 100:
            # breakpoint()
            max_pos = torch.where(relevance_norm == max_num)
            A = relevance_norm[max_pos]
            B = out_relevance[0][max_pos]
            # C = input_a[max_pos]
            # D = input_b[max_pos]
            pass

        return (relevance_a, relevance_b, None, None)


class add_custom_fn(Function):
  
    @staticmethod
    def forward(ctx, input_a, input_b,id = "", inplace=False, epsilon=1e-6):
    
        outputs = input_a + input_b
        if any([inp.requires_grad for inp in (input_a, input_b)]):
            ctx.save_for_backward(input_a, input_b)
            ctx.epsilon, ctx.inplace, ctx.id = epsilon, inplace, id

        return outputs

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        #TODO: replace for conservation check with requires grad stuff

        input_a, input_b = ctx.saved_tensors
        id               = ctx.id
        if ctx.inplace:
            relevance_norm = out_relevance[0].div_(_stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True))

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm.mul_(input_b)

        else:
            relevance_norm = out_relevance[0] / _stabilize(input_a + input_b, epsilon=ctx.epsilon, inplace=True)

            relevance_a = relevance_norm * input_a
            relevance_b = relevance_norm * input_b

        if is_debug:
            print(f"\tLAYER: {id}")
            print(f"\tA: {relevance_a.shape}")

        #if id == "embedding_layer2":
        #    relevance_a = relevance_b
        #if id == "embedding_layer1":
        #    print(relevance_a)
            
        return (relevance_a, relevance_b, None, None, None)



class rms_norm_identity_fn(Function):
    """
    Computes relevance for the LlamaRMSNorm layer according to Proposition 3.4 and Equation 9 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    Since we apply the identity rule also to weight * hidden_states.to(input_dtype), we can apply the identity rule to the whole layer, i.e.
    distributing the relevance 100% to the input.

    Parameters:
    -----------
    hidden_states: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    variance_epsilon: float
        Small value to stabilize the denominator
    """

    @staticmethod
    def forward(ctx, hidden_states, weight, variance_epsilon):

        #if weight.device != hidden_states.device:
        #    weight = weight.to(hidden_states.device)

        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)

        return weight * hidden_states.to(input_dtype)

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        return out_relevance + (None, None)


class mul2_fn(Function):
    """
    Uniform LRP rule for elementwise multiplication (along all dimensions) of two tensors according to Proposition 3.2 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'

    If one of the inputs is a constant or does not require gradients, the relevance is distributed 100% to the other input.

    Parameters:
    -----------
    input_a: torch.Tensor
        The first input tensor
    input_b: torch.Tensor
        The second input tensor
    inplace: bool
        Whether to perform the operation in place during the backward pass, will overwrite the relevance at the output
    """


    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False):

        ctx.requires_grads = [i for i, inp in enumerate((input_a, input_b)) if isinstance(inp, torch.Tensor) and inp.requires_grad]
        ctx.inplace = inplace

        return input_a * input_b

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        n_required = len(ctx.requires_grads)

        if ctx.inplace:
            out_relevance = out_relevance[0].div_(n_required)
        else:
            out_relevance = out_relevance[0] / n_required

        # only return relevance at requires_grad indices else None
        return tuple(out_relevance if i in ctx.requires_grads else None for i in range(2)) + (None,)





class mulCustom_fn(Function):
   


    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False):

        ctx.requires_grads = [i for i, inp in enumerate((input_a, input_b)) if isinstance(inp, torch.Tensor) and inp.requires_grad]
        ctx.inplace = inplace

        return input_a * input_b

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        n_required = len(ctx.requires_grads)

        if ctx.inplace:
            out_relevance = out_relevance[0].div_(n_required)
        else:
            out_relevance = out_relevance[0] / n_required

        # only return relevance at requires_grad indices else None
        return tuple(out_relevance if i in ctx.requires_grads else None for i in range(2)) + (None,)


class mulPos_fn(Function):
   

    @staticmethod
    def forward(ctx, input_a, input_b, inplace=False):

        ctx.requires_grads = [i for i, inp in enumerate((input_a, input_b)) if isinstance(inp, torch.Tensor) and inp.requires_grad]
        ctx.inplace = inplace

        return input_a * input_b

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        n_required = len(ctx.requires_grads)

        if ctx.inplace:
            out_relevance = out_relevance[0].div_(n_required)
        else:
            out_relevance = out_relevance[0] / n_required

        # only return relevance at requires_grad indices else None
        return tuple(out_relevance if i in ctx.requires_grads else None for i in range(2)) + (None,)



class mean_fn(Function):
    """
    Epsilon LRP rule for the mean operation.

    Parameters:
    -----------
    x: torch.Tensor
        The input tensor
    dim: int
        The dimension to apply the mean function
    keep_dim: bool
        Whether to keep the dimension after applying the mean function
    epsilon: float
        Small value to stabilize the denominator
    """

    @staticmethod
    def forward(ctx, x, dim, keepdim, epsilon=1e-6):

        y = x.mean(dim, keepdim)
    
        ctx.save_for_backward(x)
        ctx.epsilon, ctx.dim, ctx.keepdim = epsilon, dim, keepdim

        return y

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        x, = ctx.saved_tensors

        x_sum = x.sum(ctx.dim, keepdim=True)

        if ctx.keepdim is False:
            out_relevance = out_relevance[0].unsqueeze(ctx.dim)
        else:
            out_relevance = out_relevance[0]

        relevance = x * out_relevance / _stabilize(x_sum, ctx.epsilon, inplace=True)

        if ctx.keepdim is False:
            relevance = relevance.squeeze(ctx.dim)

        return (relevance, None, None, None)
    

class layer_norm_grad_fn(Function):
    """
    A mixture of identity and epsilon rules for standard nn.LayerNorm operations:
    Idenitiy rule for element-wise (y * weight) because single input single output. Identity rule on 1/std because of Proposition 3.4 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'. 
    (x - mean) is a linear operation, so we apply the epsilon rule on it.

    To implement this, we do a trick: We differentiate the whole layer, while detaching the std operation from the graph.
    This is then equivalent to all the rules discussed above! This is slightly faster than implementing everything in pure lxt.

    Parameters:
    -----------
    hidden_states: torch.Tensor
        The input tensor
    weight: torch.Tensor
        The weight tensor
    variance_epsilon: float
        Small value to stabilize the denominator
    """

    @staticmethod
    def forward(ctx, x, weight, bias, variance_epsilon, epsilon=1e-6):

        with torch.enable_grad():

            mean = x.mean(dim=-1, keepdim=True)
            var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
            std = (var + variance_epsilon).sqrt()
            y = (x - mean) / std.detach() # detach std operation will remove it from computational graph i.e. identity rule on x/std
            if weight is not None:
                y *= weight
            if bias is not None:
                y += bias

            ctx.save_for_backward(x, y)
            ctx.epsilon = epsilon

        return y.detach()

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        x, y = ctx.saved_tensors

        relevance_norm = out_relevance[0] / _stabilize(y, ctx.epsilon, False)

        grads, = torch.autograd.grad(y, x, relevance_norm)

        return (grads*x, None, None, None, None)


class normalize_identity_fn(Function):
    """
    Applies the identity rule on the torch.nn.functional.normalize operation according to Proposition 3.4 of the paper
    'AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers'


    Parameters:
    -----------
    input: torch.Tensor
        The input tensor
    p: float
        The power for the norm computation
    dim: int
        The dimension to apply the normalization
    eps: float
        Small value to stabilize the denominator
    """

    @staticmethod
    def forward(ctx, input, p, dim, eps):

        return F.normalize(input, p=p, dim=dim, eps=eps)

    @staticmethod
    @conservation_check_wrap
    def backward(ctx, *out_relevance):

        return out_relevance + (None, None, None)