from functools import partial



DEFAULT_PATHS = {
    'original_models_dir'    : 'original_models/', 
    'finetuned_models_dir'   : 'finetuned_models/', 
    'results_dir_root'       : 'finetuned_models/', 

}


#chosen randmoly
EPOCHS_TO_PERTURBATE = {

}



MODEL_VARIANTS = {
    'baseline': {'components_with_grad': {'all': True, 'components': ["score.weight"]}},
    'baseline2': {'components_with_grad': {'all': False, 'components': ["score.weight"]}},
}


   
def get_config(args, pert = False):
    if args.variant == 'baseline2':
        args.quant = True

    if args.model_size == 'llama_3_8b': 
        args.original_models       = f"/data/xxxx/Llama-3.1-8B-Instruct" 
    if args.model_size == 'llama_2_7b':
        args.original_models = "/data/xxxx/llama-2-7b-chat-hf"
    if args.model_size == "llama_2_13b":
        args.original_models       = f"/data/xxxx/llama-2-13b-chat-hf" 
    if args.model_size == "llama_3_70b":
        args.original_models       = f"/data/xxxx/Llama-3.3-70B-Instruct" 

    args.pretrained_model_path = f"{DEFAULT_PATHS['results_dir_root']}{args.dataset}/{args.model_size}/{args.variant}" 
    if args.variant not in MODEL_VARIANTS:
        print("must choose existing variant")
        exit(1)
    args.model_components = MODEL_VARIANTS[args.variant]

    args.attn_layer = args.variant



    if 'attn_act_relu' in args.attn_layer:
        args.attn_layer = 'attn_act_relu'
    if 'attn_act_sigmoid' in args.attn_layer:
        args.attn_layer = 'attn_act_sigmoid'

    if args.sequence_length == None:
        args.sequence_length = 4096 if args.model_size == 'llama_2_7b' else 2048



    args.ext = f"{args.model_size}" if args.quant== False else f"{args.model_size}_quant"
    

    if pert:
        if args.dataset == 'imdb':
            if args.model_size == 'llama_3_8b': 
                args.model_checkpoint = "finetuned_models/imdb/llama_3_8b/baseline/best_checkpoint/pytorch_model.bin"
            if args.model_size == 'llama_2_7b':
                args.model_checkpoint = "finetuned_models/imdb/llama_2_7b/baseline/best_checkpoint/pytorch_model.bin"
            if args.model_size == "llama_2_13b":
                args.model_checkpoint = "finetuned_models/imdb/llama_2_13b/baseline/best_checkpoint/pytorch_model.bin"
        else:
            if args.model_size == 'llama_3_8b':
                args.model_checkpoint = "/data/xxxx/Llama-3.1-8B-Instruct"
            if args.model_size == 'llama_2_13b':
                args.model_checkpoint = "/data/xxxx/llama-2-13b-chat-hf"
            if args.model_size == 'llama_2_7b':
                args.model_checkpoint = f"/data/xxxx/llama-2-7b-chat-hf"
            if args.model_size == 'llama_3_70b':
                args.model_checkpoint = f"/data/xxxx/Llama-3.3-70B-Instruct"
            
     
        return
    if args.finetune:
        if args.finetune not in MODEL_VARIANTS:
            print("must choose existing variant to finetune")
            exit(1)
        else: 
            args.finetuned_attn_layer = args.finetune
            args.finetuned_model_path = f"{DEFAULT_PATHS['results_dir_root']}{args.dataset}/{args.model_size}/{args.finetune}" 


    if args.finetune and args.resume:
        print("can either only resume or only finetune (finetune is the start)")
        exit(1)



    
