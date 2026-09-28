# Can Layer-wise Relevance Propagation Capture Competition Among Transformer Logits?

## Reproducibility of Experiments

### Vision
- Segmentation Tests:
  * Download the data [gtsegs_ijcv.mat], and place it in the main folder.
  * Run the following:  <pre> ``` python analyze_seg_results.py  --check-all ``` </pre> 
    
- Perturbation Tests: 
  * Download the weights (.pth file) for [DeiT] (Tiny, Small, or Base)
  * Download the [Imagenet] dataset. In config.py, line 25, put the download path
  * Run the following:  <pre> ```python analyze_pert_results.py --check-all --fract <> --model <*.pth> --batch-size <> ``` </pre> 

### NLP
- Finetune:
  To finetune Llama-Tiny and Llama-2-7b on the IMDB dataset, do as follows:
  * make NLP/ your current working directory
  * Download [IMDB Moview Reviews], and place it in /attDatasets
  * Run the following:  <pre> ```python main_imdb.py --num-warmup-steps 5 --lr 5e-4 --model-size {llama_tiny | llama_2_7b}``` </pre>
  * Both models should converge to 92% accuracy within ~10 epochs.
- Perturbation Tests:
  We provide emperical results in the article for [IMDB Moview Reviews], [ARC-Easy], and [Wikipedia]. To reproduce the results, run:  <pre> ```python eval_pert_arc.py --mode pert --model-size {llama_3_8b} --pe --single-norm --k 10``` </pre> <pre> ```python eval_pert_wiki.py --mode pert --model-size {llama_3_8b} --pe --single-norm --k 1000``` </pre> <pre> ```python eval_pert_imdb.py --mode pert --model-size {llama_tiny | llama_2_7b} --pe --single-norm``` </pre>

## Acknowledgments
The code is inspired by PE-LRP. Thanks for their wonderful works.
