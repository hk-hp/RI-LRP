import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3' 
os.environ['HF_ENDPOINT'] = 'yyyyyhf-mirror.com'
# 3 code 2 code
# 0 wiki 1 math


import os
import torch
from transformers import AutoTokenizer
from transformers import BitsAndBytesConfig

import config
from lxt.models.llama_PE import LlamaForCausalLM, attnlrp
from lxt.models.llama_PE import attnlrp
from llama_engine import run_LRP as run_LRP
# from llama_engine_step import run_LRP

import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning) 
import os
import json
import gc
from helper_scripts.helper_functions import update_json
import random
    

import argparse
def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentation')

    parser.add_argument('--mode', type=str,
                                choices=['pert', 'analyze'],
                                default='pert',
                                help='')
    parser.add_argument('--clamp', action='store_true')
    parser.add_argument('--reverse_default_abs', action='store_true')
   
    parser.add_argument('--model-size', type=str,
                            choices=['llama_2_7b', 'llama_3_8b', 'llama_2_13b'],
                            default='llama_3_8b',
                            help='')

    parser.add_argument('--pe', action='store_true')
    parser.add_argument('--debug', action='store_true')

    parser.add_argument('--reform', action='store_true')
    parser.add_argument('--without-abs', action='store_true')
    parser.add_argument('--single-norm', action='store_true')
    parser.add_argument('--experimental', action='store_true')


    parser.add_argument('--sep_heads', action='store_true')

    parser.add_argument('--quant', action='store_true')
    parser.add_argument('--eval', action='store_true')

    
    parser.add_argument('--sequence-length', type=int,
                           )

    parser.add_argument('--variant', type=str,
                           default="baseline")
    parser.add_argument('--pe_only', action='store_true')

    args = parser.parse_args()
    args.dataset = 'wiki'

    args.pe = True #################################
    args.reform = True 
    # args.quant=True

    if (args.pe_only and not args.pe) or (args.reform and not args.pe):
        print("no")
        exit(1)

    config.get_config(args, pert=True)

    if args.debug:
        args.pe = True
        args.reform = True
        args.single_norm = True
        args.without_abs = True
        args.clamp = True

    model_dir = f"code"  # pert_results_wiki
    args.model_dir = model_dir


    model_dir = model_dir if args.reverse_default_abs == False else f"reverse_wiki/{model_dir}"


    model_dir = f"{model_dir}/abs" if args.without_abs == False else f"{model_dir}/no_abs"


    args.save_dir = f'para_result/{model_dir}/{args.ext}'


    if args.debug:
        args.save_dir =f'finetuned_models/{model_dir}/debug/{args.ext}'
    
    if args.eval:
        args.save_dir = f'finetuned_models/eval/wiki/{args.ext}'
       
    os.makedirs(args.save_dir, exist_ok=True)
    return args


#path = "meta-llama/Llama-3.1-8B-Instruct"
#
#if args.model_size == 'llama_tiny':
#    path = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#if args.model_size == 'llama_2_7b':
#    path = f"original_models/{args.model_size}/vanilla" 

def eval_pert(args, top_k = 10):


    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16, # use bfloat16 to prevent numerical overflow
    )

    #model_dir = f"{args.model_size}" if args.quant == False else f"{args.model_size}_QUANT"
    #model_dir = f"{model_dir}_KEEP" if args.should_keep == True else model_dir
    #
    #save_dir = f'finetuned_models/{model_dir}/pert_results_wiki'
    #os.makedirs(save_dir, exist_ok=True)


    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    RANDOM_SEED = 42
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


    MAX_LEN = 512
    BATCH_SIZE = 1

    if args.quant:
        model = LlamaForCausalLM.from_pretrained(args.model_checkpoint, torch_dtype=torch.bfloat16,quantization_config=quantization_config, device_map="cuda", low_cpu_mem_usage = True)
    #model = LlamaForCausalLM.from_pretrained(path, quantization_config=quantization_config, torch_dtype=torch.bfloat16, device_map="cuda")
    else:
        model = LlamaForCausalLM.from_pretrained(args.model_checkpoint, device_map="cuda", torch_dtype=torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_checkpoint)
    if tokenizer.unk_token_id == None:
        #tokenizer.unk_token_id = tokenizer.convert_tokens_to_ids("<|unkown|>")
        tokenizer.unk_token_id = tokenizer.convert_tokens_to_ids("#")
     
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    

    #model.to(device)
    # 输出的softmax开始传播

    model.gradient_checkpointing_enable()
    attnlrp.register(model)

    for index in range(0, 5):
        sample_nums = [1, 5, 10, 20, 50, 100, 150, 200]
        for sample_num in sample_nums:
            if args.model_dir == 'pert_results_wiki':
                from attDatasets.wiki_dataset import load_wiki_dataset, create_data_loader
                df = load_wiki_dataset(num=2500)[1500:]
                df = random.sample(df, sample_num)
                test_data_loader = create_data_loader(df, tokenizer, MAX_LEN, BATCH_SIZE)
            elif args.model_dir == "math":
                from attDatasets.math import load_math_dataset, create_data_loader
                df = load_math_dataset(num=500)[300:]
                df = df.sample(n=sample_num)
                test_data_loader = create_data_loader(df, tokenizer, MAX_LEN, BATCH_SIZE)
            elif args.model_dir == "code":
                from attDatasets.code import load_code_dataset, create_data_loader
                df = load_code_dataset(num=1860)[1000:]
                df = df.sample(n=sample_num)
                test_data_loader = create_data_loader(df, tokenizer, MAX_LEN, BATCH_SIZE)

            # np.random.seed(42)
            # log_samples = np.exp(np.random.uniform(0, np.log(128256), 100)).astype(int)
            # samples_top = sorted(list(set(np.clip(log_samples, 1, 128256).tolist())))
            samples_top = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 20, 24, 27, 30, 31, 35, 38, 39, 45, 49, 66, 67, 74, 81, 96, 152, 160, 177, 213, 258, 332, 338, 423, 453, 467, 479, 591, 620, 736, 1061, 1132, 1142, 1176, 1268, 1334, 1527, 1805, 2422, 3126, 4080, 4138, 4398, 5294, 5331, 5483, 7693, 8672, 8703, 8804, 9108, 10250, 12522, 13469, 14636, 17110, 17872, 25632, 26576, 34037, 37226, 44144, 51168, 62955, 70304, 71832, 85609, 89683, 90027, 109924]

            for top_k in samples_top:
                print(f"Processing top_k={top_k}")

                result = run_LRP(model,
                    test_data_loader,
                    tokenizer,
                    isBinary=False,
                    withPE = args.pe,
                    reform=args.reform,
                    pe_only = args.pe_only,
                    withoutABS = args.without_abs,
                    clamp = args.clamp,
                    sep_heads = args.sep_heads,
                    single_norm = args.single_norm,
                    experimental = args.experimental,
                    save_dir = args.save_dir,

                    dataset="wiki",
                    eval = args.eval,
                    top_k = top_k,

                    )
                update_json(f'{args.save_dir}/eval.json', {f'{index}-{sample_num}-{top_k}': result})

if __name__ == "__main__":
    args          = parse_args()

    top_k = 10
    print(top_k)

    if args.mode == "pert":
        eval_pert(args, top_k = top_k)
    