import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 

import transformers
import torch
from transformers import AutoTokenizer
from transformers import BitsAndBytesConfig, get_linear_schedule_with_warmup
import config
import matplotlib.pyplot as plt
from lxt.models.llama_PE import LlamaForCausalLM, attnlrp, LlamaForTokenClassification, LlamaForSequenceClassification
from helper_scripts.helper_functions import update_json
from attDatasets.imdb import load_imdb, MovieReviewDataset, create_data_loader
from tqdm import tqdm
from lxt.utils import pdf_heatmap, clean_tokens
from utils import flip, get_latest_checkpoint
from sklearn.metrics import auc

import numpy as np
import pandas as pd
import seaborn as sns
from pylab import rcParams
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict
from textwrap import wrap
from llama_engine import run_LRP

from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch import nn
import copy
import warnings
warnings.filterwarnings("ignore", category=FutureWarning) 
import os
import json

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentation')
    parser.add_argument('--model-size', type=str,
                            default='llama_2_7b',
                            help='')
    parser.add_argument('--variant', type=str,
                           default="baseline")
    parser.add_argument('--fract', type=float,
                            default=0.3,
                            help='')
    parser.add_argument('--pe', action='store_true')
    parser.add_argument('--reform', action='store_true')
    parser.add_argument('--mode', type=str,
                                choices=['pert', 'analyze'],
                                default='pert',
                                help='')
    parser.add_argument('--pe_only', action='store_true')
    parser.add_argument('--quant', action='store_true')
    parser.add_argument('--experimental', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--clamp', action='store_true')
    parser.add_argument('--reverse_default_abs', action='store_true')


    parser.add_argument('--sep_heads', action='store_true')


    parser.add_argument('--sequence-length', type=int,
                           )
    parser.add_argument('--trained_model', type=str,)

    parser.add_argument('--rule_matmul', action='store_true')


    parser.add_argument('--no-padding', action='store_true')
    parser.add_argument('--without-abs', action='store_true')
    parser.add_argument('--single-norm', action='store_true')





    args = parser.parse_args()
    args.dataset = 'imdb'

    if (args.pe_only and not args.pe) or (args.reform and not args.pe)  or (args.rule_matmul and not args.pe):
        print("no")
        exit(1)

    config.get_config(args, pert=True)
    model_dir = f"pert_results" if args.no_padding == False else f"pert_results/no_padding"
    model_dir = model_dir if args.reverse_default_abs == False else f"{model_dir}/reverse_default_abs"

    if args.single_norm:
        model_dir = f"{model_dir}/abs" if args.without_abs == False else f"{model_dir}/no_abs"
    
    args.pe = True #################################
    args.reform = True 

    args.save_dir = f'final_result/{model_dir}/{args.ext}'

    if args.debug:
        args.save_dir = 'finetuned_models/pert_results/debug'
        args.pe = True
        args.reform = True
        args.single_norm = True
        args.without_abs = True
        args.clamp = True



        args.fract = 0.0001


    os.makedirs(args.save_dir, exist_ok=True)
    return args


def analyze(args):
    root_dir = 'finetuned_models'
    model_dirs = ['pert_results', 'pert_results/abs', 'pert_results/no_abs']
    dirs = [f'{root_dir}/{model_dir}/{args.ext}' for model_dir in model_dirs]

    res = []
    for dir in dirs:
        if os.path.isdir(dir):
            for root, dirs, files in os.walk(dir):
                for file in files:
                    if file.endswith('.json'):
                        path = os.path.join(dir, file)
                        print(os.path.join(dir, file))
                        name = "baseline"

                        if "peOnly" in path:
                            name = "PE Only"
                        elif "_pe.json" in path:
                            name = "AttnLRP+PE"
                        if "abs" in path and "no_abs" not in path:
                            name = f"{name} (abs)"
                        if "experimental" in path:
                            name = f"{name}+experimental"
                        if "clamp" in path:
                            name = f"{name}+clamp"
                        if "Reform" in path:
                            name = f"{name}+reform"
                        if "ruleMatmul" in path:
                            name = f"{name}+ruleMatmul"
                        if "sepHeads" in path:
                            name = f"{name}+sepHeads"
                        with open(path, 'r') as file:
                            data = json.load(file)
                        curr = [name,data["generate_AU_AC"], data["generate_AU_MSE"], data["pruning_AU_AC"], data["pruning_AU_MSE"], data["LERF"], data["MERF"] ]
                        res.append(curr)
        else:
            print(f"{dir} is not a directory.")
            exit(1)
   
    
    
    latex_code = r'\begin{table}[h!]\centering' + '\n' + r'\begin{tabular}{c c c c c |c c c}' + '\n' 
    latex_code += r'\hline & \multicolumn{2}{c}{Generation} & \multicolumn{2}{c|}{Pruning}' r'\\ ' +'\n'
    latex_code += r'& AUAC $\uparrow$ & AU-MSE $\downarrow$ & AUAC $\uparrow$ & AU-MSE $\downarrow$ & LERF $\downarrow$ & MERF $\uparrow$' r'\\ ' +'\hline \n'
    res.sort( key=lambda x: x[0])

    for elem in res:
      row = elem[0]
      for cat in elem[1:]:
        row += f' & {cat:.3f}'
      row += r'\\ ' f'\n'
      latex_code += row
      
    latex_code += "\\hline\n\\end{tabular}\n\\caption{Segmentation Results using}\n\\end{table}"

    print(latex_code)



def eval_pert(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    RANDOM_SEED = 42
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    PATH = args.original_models
    MAX_LEN = 512
    BATCH_SIZE = 1

    #if args.model_size == 'llama_tiny': 
    #    model_checkpoint = "finetuned_models/imdb/llama_tiny/baseline/checkpoint_0/pytorch_model.bin"
    #if args.model_size == 'llama_2_7b':
    #    model_checkpoint = "finetuned_models/imdb/llama_2_7b/baseline/best_checkpoint/pytorch_model.bin"
    #    if args.variant == "baseline2":
    #        model_checkpoint = "finetuned_models/imdb/llama_2_7b/baseline2/best_checkpoint/pytorch_model.bin"
    #


    tokenizer = AutoTokenizer.from_pretrained(PATH)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = getattr(torch, "float16")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_quant_type="nf4", 
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    #original

    if args.quant:
        llamaModel = LlamaForSequenceClassification.from_pretrained(PATH, torch_dtype=torch.bfloat16, device_map="cuda", quantization_config=bnb_config, attn_implementation="eager")
    else:
        llamaModel = LlamaForSequenceClassification.from_pretrained(PATH,  device_map="cuda",  attn_implementation="eager")
    #torch_dtype=torch.bfloat16,


    conf = llamaModel.config
    conf.num_labels = 2
    conf.pad_token_id = tokenizer.pad_token_id

    #sequence_length = args.sequence_length
    #current
    #kwargs = {"attn_layer": args.attn_layer, "sequence_length": sequence_length }
    #last_checkpoint_dir = get_latest_checkpoint(args.pretrained_model_path)
    #last_checkpoint = f'{last_checkpoint_dir}/pytorch_model.bin' 
    print(args.model_checkpoint)
    print(args.save_dir)
    print(args.ext)
    

    model = LlamaForSequenceClassification.from_pretrained(args.model_checkpoint, config = conf,  torch_dtype=torch.bfloat16, device_map="cuda")

    model.to(device) 




    df = load_imdb(num=None)
    df_train, df_test = train_test_split(df, test_size=args.fract, random_state=RANDOM_SEED)
    test_data_loader = create_data_loader(df_test, tokenizer, MAX_LEN, BATCH_SIZE,args.no_padding)

    # optional gradient checkpointing to save memory (2x forward pass)
    model.gradient_checkpointing_enable()

    # apply AttnLRP rules
    attnlrp.register(model)
    run_LRP(model,
        test_data_loader,
        tokenizer,
        isBinary=True,
        withPE = args.pe,
        reform=args.reform,
        pe_only = args.pe_only,
        withoutABS = args.without_abs,
        clamp = args.clamp,
        sep_heads = args.sep_heads,
        single_norm = args.single_norm,
        rule_matmul = args.rule_matmul,
     
        experimental = args.experimental,
        reverse_default_abs = args.reverse_default_abs,
        save_dir = args.save_dir,

               )

   
if __name__ == "__main__":
    args          = parse_args()
    if args.mode == "pert":
        eval_pert(args)
    else:
        analyze(args)
       