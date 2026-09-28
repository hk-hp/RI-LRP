#!/usr/bin/env python
"""
workflow.py -- Unified PE-AWARE-LRP perturbation analysis pipeline.

Merges the functionality previously split across:
  - analyze_pert_results.py   (top-level orchestration, multi-method)
  - evaluate_perturbations.py (mid-level: vis-gen + pert-eval for one method)
  - generate_visualizations.py (saliency / attribution map generation)
  - generate_perturbations.py (perturbation insertion & AUC evaluation)

Usage:
  python workflow.py --data-path /path/to/data --data-set IMNET100 --model checkpoint.pth
  python workflow.py --check-all --data-path /path/to/data --data-set IMNET100 --model checkpoint.pth
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2' 

import re
import json
import glob
import shutil
import argparse

import torch
import numpy as np
import h5py
from tqdm import tqdm
from sklearn.metrics import auc
from torchvision import transforms, datasets
from torchvision.transforms import GaussianBlur
from torch.utils.data import DataLoader, SubsetRandomSampler
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

# Project-local imports
import config
from misc.helper_functions import update_json
from baselines.ViT.misc_functions import *
from ViT_explanation_generator import Baselines, LRP
from models.model_train import deit_tiny_patch16_224 as vit_LRP
# from models.model_train import deit_base_patch16_224 as vit_LRP
# from models.model_train import deit_small_patch16_224 as vit_LRP
from models.model_handler import model_env
from dataset.expl_hdf5 import ImagenetResults
from deit.datasets import build_dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEBUG_MAX_ITER = 3

IMAGENET_NORMALIZE = transforms.Compose([
    transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
])

# ---------------------------------------------------------------------------
# Unified argument parser
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='PE-AWARE-LRP Perturbation Analysis Workflow')

    # ---- Model & data ----
    parser.add_argument('--model', type=str,
                        default='data/Deit/deit_tiny_patch16_224-a1311bcf.pth', 
                        help='Path to custom trained model checkpoint')
    parser.add_argument('--data-path', type=str, help='Path to dataset root')
    parser.add_argument('--data-set', default='IMNET',
                        choices=['IMNET100', 'CIFAR', 'IMNET', 'INAT', 'INAT19'],
                        type=str, help='Dataset name')

    # ---- Method ----
    parser.add_argument('--method', type=str, default='custom_lrp',
                        help='Attribution / LRP method')

    # ---- Perturbation controls ----
    parser.add_argument('--normalized-pert', type=int, default=0, choices=[0, 1])
    parser.add_argument('--fract', type=float, default=0.1,
                        help='Fraction of dataset to use')
    parser.add_argument('--neg', type=int, choices=[0, 1], default=0,
                        help='Use negative of saliency maps')
    parser.add_argument('--scale', type=str, default='per', choices=['per', '100'],
                        help='Perturbation scale: percentage or absolute pixels')

    # ---- Runtime ----
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--input-size', default=224, type=int, help='Image input size')
    parser.add_argument('--eval-crop-ratio', default=0.875, type=float,
                        help='Crop ratio for evaluation')
    parser.add_argument('--pin-mem', action='store_true', default=True,
                        help='Pin CPU memory in DataLoader')

    # ---- LRP / ViT tweaks ----
    parser.add_argument('--variant', default='basic', type=str, help='Model variant')
    parser.add_argument('--lmd', type=float, default=10, help='Lambda')
    parser.add_argument('--vis-class', type=str, default='top',
                        choices=['top', 'target', 'index'], help='Which class to visualize')
    parser.add_argument('--class-id', type=int, default=0, help='Class id when vis-class=index')
    parser.add_argument('--cls-agn', action='store_true', default=False)
    parser.add_argument('--no-ia', action='store_true', default=False)
    parser.add_argument('--no-fx', action='store_true', default=False)
    parser.add_argument('--no-fgx', action='store_true', default=False)
    parser.add_argument('--no-m', action='store_true', default=False)
    parser.add_argument('--no-reg', action='store_true', default=False)
    parser.add_argument('--is-ablation', type=bool, default=False)

    # ---- Flags ----
    parser.add_argument('--grid', action='store_true', help='Grid search over LRP rules')
    parser.add_argument('--both', action='store_true',
                        help='Run both positive and negative perturbations')
    parser.add_argument('--check-all', action='store_true',
                        help='Run all configured LRP methods')
    parser.add_argument('--pass-vis', action='store_true',
                        help='Skip visualization generation')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: only first few samples')
    parser.add_argument('--wrong', action='store_true', default=False,
                        help='Only evaluate wrongly-classified samples')
    parser.add_argument('--gen-latex', action='store_true',
                        help='Generate LaTeX tables (legacy)')
    parser.add_argument('--extended', action='store_true',
                        help='Extended evaluation (legacy)')
    parser.add_argument('--default-norm', action='store_true',
                        help='Use default normalization (legacy)')
    parser.add_argument('--generate-plots', action='store_true', default=True)

    args = parser.parse_args()
    return args


# ---------------------------------------------------------------------------
# Utility functions (from analyze_pert_results.py)
# ---------------------------------------------------------------------------

def parse_pert_results(pert_results_path=None, acc_keys=None, args=None,
                       metric=None, optional_method=None):
    """Parse perturbation AUC results from directory tree."""
    pos_values = {}
    neg_values = {}
    pos_lists = {}
    neg_lists = {}

    method = args.method if optional_method is None else optional_method

    for res_dir in os.listdir(pert_results_path):
        res_path = os.path.join(pert_results_path, res_dir)

        if not os.path.isdir(res_path):
            continue
        if 'res' not in res_dir:
            continue

        res_key = int(res_dir.split('_')[1])
        if res_key not in acc_keys:
            continue

        if ((args.normalized_pert == 0 and 'base' not in res_path) or
                (args.normalized_pert and 'base' in res_path)):
            continue

        pert_results_file = os.path.join(res_path, 'pert_results.json')
        with open(pert_results_file, 'r') as f:
            pert_data = json.load(f)
            if f'{method}_pos_auc_{metric}' not in pert_data:
                continue
            pos_values[res_key] = pert_data.get(f'{method}_pos_auc_{metric}', 0)
            neg_values[res_key] = pert_data.get(f'{method}_neg_auc_{metric}', 0)
            pos_lists[res_key] = pert_data.get(f'{method}_pos_{metric}', [])
            neg_lists[res_key] = pert_data.get(f'{method}_neg_{metric}', [])

    return pos_values, neg_values, pos_lists, neg_lists


def parse_acc_results(acc_results_path):
    """Parse accuracy results from JSON file."""
    acc_dict = {}
    with open(acc_results_path, 'r') as f:
        data = json.load(f)
        for key, value in data.items():
            if 'acc' in key:
                acc_key = int(key.split('_')[0])
                acc_value = float(value.split('Acc@1 ')[1].split(' ')[0])
                acc_dict[acc_key] = acc_value
    return acc_dict


def get_sorted_checkpoints(directory):
    """Return sorted list of checkpoint paths from directory."""
    checkpoints = []
    for root, _, files in os.walk(directory):
        for file in files:
            match = re.match(r'checkpoint_(\d+)\.pth', file)
            if match:
                number = int(match.group(1))
                relative_path = os.path.relpath(os.path.join(root, file), directory)
                checkpoints.append((number, relative_path))
    checkpoints.sort(key=lambda x: x[0])
    return [f'{directory}/{relative_path}' for _, relative_path in checkpoints]


# ---------------------------------------------------------------------------
# AUC helper (from generate_perturbations.py)
# ---------------------------------------------------------------------------

def calc_auc(perturbation_steps, matt, op, exp_name):
    """Compute AUC for a single metric matrix."""
    means = []
    for row in matt:
        non_negative_values = row[row >= -10000000]
        if non_negative_values.size > 0:
            row_mean = np.mean(non_negative_values)
        else:
            row_mean = np.nan
        means.append(row_mean)
    auc_score = auc(perturbation_steps, means)
    print(f"\n {op}: AUC: {auc_score}  | means: {means} \n")
    return {f'{exp_name}_{op}': means, f'{exp_name}_auc_{op}': auc_score}


# ---------------------------------------------------------------------------
# Visualization generation (from generate_visualizations.py)
# ---------------------------------------------------------------------------

def compute_saliency_and_save(args, sample_loader, device, lrp, baselines, vis_method_dir):
    """Generate saliency/attribution maps and store as HDF5."""
    first = True

    with h5py.File(os.path.join(vis_method_dir, 'results.hdf5'), 'a') as f:
        data_cam_pred = f.create_dataset('vis_pred',
                                         (1, 1, 224, 224),
                                         maxshape=(None, 1, 224, 224),
                                         dtype=np.float32,
                                         compression="gzip")
        data_cam_target = f.create_dataset('vis_target',
                                           (1, 1, 224, 224),
                                           maxshape=(None, 1, 224, 224),
                                           dtype=np.float32,
                                           compression="gzip")
        data_image = f.create_dataset('image',
                                      (1, 3, 224, 224),
                                      maxshape=(None, 3, 224, 224),
                                      dtype=np.float32,
                                      compression="gzip")
        data_target = f.create_dataset('target',
                                       (1,),
                                       maxshape=(None,),
                                       dtype=np.int32,
                                       compression="gzip")

        count_correct = 0

        for batch_idx, (data, target) in enumerate(tqdm(sample_loader)):
            if first:
                first = False
                data_cam_pred.resize(data_cam_pred.shape[0] + data.shape[0] - 1, axis=0)
                data_cam_target.resize(data_cam_target.shape[0] + data.shape[0] - 1, axis=0)
                data_image.resize(data_image.shape[0] + data.shape[0] - 1, axis=0)
                data_target.resize(data_target.shape[0] + data.shape[0] - 1, axis=0)
            else:
                data_cam_pred.resize(data_cam_pred.shape[0] + data.shape[0], axis=0)
                data_cam_target.resize(data_cam_target.shape[0] + data.shape[0], axis=0)
                data_image.resize(data_image.shape[0] + data.shape[0], axis=0)
                data_target.resize(data_target.shape[0] + data.shape[0], axis=0)

            data_image[-data.shape[0]:] = data.data.cpu().numpy()
            data_target[-data.shape[0]:] = target.data.cpu().numpy()

            target = target.to(device)
            data = IMAGENET_NORMALIZE(data)
            data = data.to(device)
            data.requires_grad_()

            if 'custom_lrp' in args.method:
                Res_pred = lrp.generate_LRP(
                    data, method=args.method, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, index=None
                ).reshape(data.shape[0], 14, 14)
                Res_pred = Res_pred.unsqueeze(1).detach()
                Res_target = lrp.generate_LRP(
                    data, method=args.method, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, index=target
                ).reshape(data.shape[0], 14, 14).unsqueeze(1).detach()

            elif args.method == 'rollout':
                print("FIXME: make sure which model is sent out for this method")
                exit(1)

            elif args.method == 'lrp':
                Res_pred = lrp.generate_LRP(
                    data, start_layer=1, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, index=None
                ).reshape(data.shape[0], 14, 14).detach()
                Res_target = lrp.generate_LRP(
                    data, start_layer=1, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, index=target
                ).reshape(data.shape[0], 14, 14).detach()

            elif args.method == 'transformer_attribution' or args.method == 'attribution_with_detach':
                Res_pred = lrp.generate_LRP(
                    data, start_layer=1, method='grad', cp_rule=args.cp_rule, index=None
                ).reshape(data.shape[0], 1, 14, 14)
                Res_target = lrp.generate_LRP(
                    data, start_layer=1, method='grad', cp_rule=args.cp_rule, index=target
                ).reshape(data.shape[0], 1, 14, 14)

            elif 'full_lrp' in args.method:
                Res_pred = lrp.generate_LRP(
                    data, method=args.method, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, conv_prop_rule=args.conv_prop_rule, index=None
                ).reshape(data.shape[0], 1, 224, 224).detach()
                Res_target = lrp.generate_LRP(
                    data, method=args.method, cp_rule=args.cp_rule,
                    prop_rules=args.prop_rules, conv_prop_rule=args.conv_prop_rule, index=target
                ).reshape(data.shape[0], 1, 224, 224).detach()

            elif args.method == 'lrp_last_layer':
                pass

            elif args.method == 'attn_last_layer':
                Res_pred = lrp.generate_LRP(
                    data, method='last_layer_attn', cp_rule=args.cp_rule,
                    is_ablation=args.is_ablation
                ).reshape(data.shape[0], 1, 14, 14)
                Res_target = Res_pred

            elif args.method == 'attn_gradcam':
                print("FIXME: make sure which model is sent out for this method")
                exit(1)

            # Upsample non-full_lrp methods
            if 'full_lrp' not in args.method and args.method != 'input_grads':
                Res_pred = torch.nn.functional.interpolate(
                    Res_pred, scale_factor=16, mode='bilinear'
                ).cuda()
                Res_target = torch.nn.functional.interpolate(
                    Res_target, scale_factor=16, mode='bilinear'
                ).cuda()

            # Normalize per-sample to [0, 1]
            for i in range(data.shape[0]):
                curr_map_pred = Res_pred[i, 0, :, :]
                Res_pred[i, 0, :, :] = (curr_map_pred - curr_map_pred.min()) / (
                    curr_map_pred.max() - curr_map_pred.min() + 1e-12)
                curr_map_target = Res_target[i, 0, :, :]
                Res_target[i, 0, :, :] = (curr_map_target - curr_map_target.min()) / (
                    curr_map_target.max() - curr_map_target.min() + 1e-12)

            data_cam_pred[-data.shape[0]:] = Res_pred.data.cpu().numpy()
            data_cam_target[-data.shape[0]:] = Res_target.data.cpu().numpy()

        print(f"count_correct: {count_correct}")


def setup_and_generate_visualizations(args):
    """Set up models/data and run visualization generation.

    Corresponds to the __main__ block of generate_visualizations.py.
    """
    print(f"[workflow] Generating visualizations for method={args.method}...")

    config.set_components_custom_lrp(args, gridSearch=args.grid)

    # Resolve working path
    base_path = os.path.dirname(os.path.abspath(__file__)) + '/'
    work_path = args.work_env if args.work_env else base_path
    os.makedirs(os.path.join(work_path, 'visualizations'), exist_ok=True)

    # Determine output directory
    if args.vis_class == 'index':
        out_dir = os.path.join(work_path, 'visualizations',
                               f'{args.method}/{args.vis_class}_{args.class_id}')
        os.makedirs(out_dir, exist_ok=True)
        vis_method_dir = out_dir
    else:
        ablation_fold = 'ablation' if args.is_ablation else 'not_ablation'
        out_dir = os.path.join(work_path, 'visualizations',
                               f'{args.method}/{args.vis_class}/{ablation_fold}')
        os.makedirs(out_dir, exist_ok=True)
        vis_method_dir = out_dir

    # Remove previous results if present
    try:
        os.remove(os.path.join(vis_method_dir, 'results.hdf5'))
    except OSError:
        pass

    # Device
    cuda_avail = torch.cuda.is_available()
    device = torch.device('cuda' if cuda_avail else 'cpu')

    # Base model for Baselines
    model_base = vit_LRP(pretrained=True).cuda()
    baselines = Baselines(model_base)

    # LRP model
    if args.model is not None:
        if args.data_set == 'IMNET100':
            args.nb_classes = 100
        else:
            args.nb_classes = 1000
        model_lrp = model_env(pretrained=False, args=args, hooks=True)
        checkpoint = torch.load(args.model, map_location='cpu')
        model_lrp.load_state_dict(checkpoint['model'], strict=False)
        model_lrp.to(device)
    else:
        print("Currently have to supply custom trained model")
        exit(1)

    model_lrp.eval()
    lrp = LRP(model_lrp)

    # Dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    if args.normalized_pert:
        dataset_val, _ = build_dataset(is_train=False, args=args)
    else:
        if args.data_set in ('IMNET', 'IMNET100'):
            root = os.path.join(args.data_path, 'val')
            dataset_val = datasets.ImageFolder(root, transform=transform)
        else:
            dataset_val, _ = build_dataset(is_train=False, args=args)

    np.random.seed(42)
    total_size = len(dataset_val)
    indices = list(range(total_size))
    subset_size = int(total_size * args.fract)
    random_indices = np.random.choice(indices, size=subset_size, replace=False)
    sampler = SubsetRandomSampler(random_indices)

    sample_loader = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler,
        batch_size=args.batch_size, shuffle=False,
        pin_memory=args.pin_mem, num_workers=args.num_workers,
        drop_last=True,
    )

    compute_saliency_and_save(args, sample_loader, device, lrp, baselines, vis_method_dir)
    print(f"[workflow] Visualizations saved to {vis_method_dir}")


# ---------------------------------------------------------------------------
# Perturbation evaluation (from generate_perturbations.py)
# ---------------------------------------------------------------------------

def run_perturbation_evaluation(args, imagenet_ds, device, model, sample_loader, exp_name):
    """Run perturbation insertion / AUC evaluation.

    Corresponds to eval() in generate_perturbations.py.
    """
    num_samples = 0
    num_correct_model = np.zeros((len(imagenet_ds),))
    dissimilarity_model = np.zeros((len(imagenet_ds),))
    model_index = 0

    if args.scale == 'per':
        base_size = 224 * 224
        perturbation_steps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    elif args.scale == '100':
        base_size = 100
        perturbation_steps = [5, 10, 15, 20, 25, 30, 35, 40, 45]
    else:
        raise Exception('scale not valid')

    # Pre-allocate result arrays
    correctence_target_precentage = np.full((9, len(imagenet_ds)), -1)
    correctence_top_precentage = np.full((9, len(imagenet_ds)), -1)
    correctence_target_precentage_blurred = np.full((9, len(imagenet_ds)), -1)
    correctence_top_precentage_blurred = np.full((9, len(imagenet_ds)), -1)
    correctence_target_precentage_averaged = np.full((9, len(imagenet_ds)), -1)
    correctence_top_precentage_averaged = np.full((9, len(imagenet_ds)), -1)

    logit_pertubed_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)
    logit_pertubed_blurred_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)
    logit_pertubed_averaged_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)
    probability_pertubed_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)
    probability_pertubed_blurred_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)
    probability_pertubed_averaged_ARR = np.full((9, len(imagenet_ds)), -1, dtype=np.float64)

    num_correct_pertub = np.zeros((9, len(imagenet_ds)))
    dissimilarity_pertub = np.zeros((9, len(imagenet_ds)))
    logit_diff_pertub = np.zeros((9, len(imagenet_ds)))
    prob_diff_pertub = np.zeros((9, len(imagenet_ds)))
    perturb_index = 0
    iter_count = 0
    last_label = None

    blur_transform = GaussianBlur(kernel_size=(51, 51), sigma=(20, 20))

    for batch_idx, (data, vis_pred, vis_target, target) in enumerate(tqdm(sample_loader)):
        if args.debug:
            if last_label is None or last_label != target:
                last_label = target
                iter_count += 1
            else:
                continue
            if iter_count > DEBUG_MAX_ITER:
                break

        num_samples += len(data)
        data = data.to(device)
        vis_pred = vis_pred.to(device)
        vis_target = vis_target.to(device)
        target = target.to(device)
        norm_data = IMAGENET_NORMALIZE(data.clone())

        # ---- Model forward on clean data ----
        pred = model(norm_data).detach()
        pred_probabilities = torch.softmax(pred, dim=1)
        pred_org_logit = pred.data.max(1, keepdim=True)[0].squeeze(1)
        pred_org_prob = pred_probabilities.data.max(1, keepdim=True)[0].squeeze(1)
        pred_class = pred.data.max(1, keepdim=True)[1].squeeze(1)

        tgt_pred = (target == pred_class).type(target.type()).data.cpu().numpy()
        num_correct_model[model_index:model_index + len(tgt_pred)] = tgt_pred

        probs = torch.softmax(pred, dim=1)
        target_probs = torch.gather(probs, 1, target[:, None])[:, 0]
        second_probs = probs.data.topk(2, dim=1)[0][:, 1]
        temp = torch.log(target_probs / second_probs).data.cpu().numpy()
        dissimilarity_model[model_index:model_index + len(temp)] = temp

        org_shape = data.shape

        # Optionally negate saliency maps
        if args.neg:
            vis_pred = -vis_pred
            vis_target = -vis_target

        vis_pred = vis_pred.reshape(org_shape[0], -1)
        vis_target = vis_target.reshape(org_shape[0], -1)

        for i in range(len(perturbation_steps)):
            _data_pred_pertubarted = data.clone()
            _data_target_pertubarted = data.clone()
            _data_blurred_pred_pertubarted = data.clone()
            _data_blurred_target_pertubarted = data.clone()
            _data_average_pred_pertubarted = data.clone()
            _data_average_target_pertubarted = data.clone()

            blurred_data = blur_transform(_data_blurred_pred_pertubarted)

            _, idx_pred = torch.topk(vis_pred, int(base_size * perturbation_steps[i]), dim=-1)
            _, idx_target = torch.topk(vis_target, int(base_size * perturbation_steps[i]), dim=-1)

            idx_pred = idx_pred.unsqueeze(1).repeat(1, org_shape[1], 1)
            idx_target = idx_target.unsqueeze(1).repeat(1, org_shape[1], 1)

            _data_pred_pertubarted = _data_pred_pertubarted.reshape(org_shape[0], org_shape[1], -1)
            _data_target_pertubarted = _data_target_pertubarted.reshape(org_shape[0], org_shape[1], -1)
            _data_blurred_pred_pertubarted = _data_blurred_pred_pertubarted.reshape(org_shape[0], org_shape[1], -1)
            _data_blurred_target_pertubarted = _data_blurred_target_pertubarted.reshape(org_shape[0], org_shape[1], -1)
            _data_average_pred_pertubarted = _data_average_pred_pertubarted.reshape(org_shape[0], org_shape[1], -1)
            _data_average_target_pertubarted = _data_average_target_pertubarted.reshape(org_shape[0], org_shape[1], -1)

            mean_pixel0 = _data_average_pred_pertubarted.mean(dim=-1, keepdim=True)
            mean_pixel0 = mean_pixel0.expand(-1, -1, idx_pred.size(-1))

            # Apply perturbations
            _data_pred_pertubarted = _data_pred_pertubarted.scatter_(-1, idx_pred, 0)
            _data_target_pertubarted = _data_target_pertubarted.scatter_(-1, idx_target, 0)

            _data_blurred_pred_pertubarted = _data_blurred_pred_pertubarted.scatter_(
                -1, idx_pred,
                blurred_data.reshape(org_shape[0], org_shape[1], -1).gather(-1, idx_pred))
            _data_blurred_target_pertubarted = _data_blurred_target_pertubarted.scatter_(
                -1, idx_target,
                blurred_data.reshape(org_shape[0], org_shape[1], -1).gather(-1, idx_target))

            _data_average_pred_pertubarted = _data_average_pred_pertubarted.scatter_(
                -1, idx_pred, mean_pixel0)
            _data_average_target_pertubarted = _data_average_target_pertubarted.scatter_(
                -1, idx_target, mean_pixel0)

            # Reshape back
            _data_pred_pertubarted = _data_pred_pertubarted.reshape(*org_shape)
            _data_target_pertubarted = _data_target_pertubarted.reshape(*org_shape)
            _data_blurred_pred_pertubarted = _data_blurred_pred_pertubarted.reshape(*org_shape)
            _data_blurred_target_pertubarted = _data_blurred_target_pertubarted.reshape(*org_shape)
            _data_average_pred_pertubarted = _data_average_pred_pertubarted.reshape(*org_shape)
            _data_average_target_pertubarted = _data_average_target_pertubarted.reshape(*org_shape)

            if args.debug:
                os.makedirs(f'testing/pert_vis/{batch_idx}', exist_ok=True)
                np.save(f"testing/pert_vis/{batch_idx}/pert_{i}",
                        _data_pred_pertubarted.cpu().numpy())
                np.save(f"testing/pert_vis/{batch_idx}/pert_black{i}",
                        _data_blurred_pred_pertubarted.cpu().numpy())

            # Normalize and forward
            _norm_data_pred_pertubarted = IMAGENET_NORMALIZE(_data_pred_pertubarted)
            _norm_data_target_pertubarted = IMAGENET_NORMALIZE(_data_target_pertubarted)
            _norm_data_blurred_pred_pertubarted = IMAGENET_NORMALIZE(_data_blurred_pred_pertubarted)
            _norm_data_blurred_target_pertubarted = IMAGENET_NORMALIZE(_data_blurred_target_pertubarted)
            _norm_data_average_pred_pertubarted = IMAGENET_NORMALIZE(_data_average_pred_pertubarted)
            _norm_data_average_target_pertubarted = IMAGENET_NORMALIZE(_data_average_target_pertubarted)

            out_data_pred_pertubarted = model(_norm_data_pred_pertubarted).detach()
            out_data_target_pertubarted = model(_norm_data_target_pertubarted).detach()
            out_data_blurred_pred_pertubarted = model(_norm_data_blurred_pred_pertubarted).detach()
            out_data_blurred_target_pertubarted = model(_norm_data_blurred_target_pertubarted).detach()
            out_data_average_pred_pertubarted = model(_norm_data_average_pred_pertubarted).detach()
            out_data_average_target_pertubarted = model(_norm_data_average_target_pertubarted).detach()

            # Logits
            logit_pertubed_predicted = out_data_pred_pertubarted[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()
            logit_pertubed_predicted_blurred = out_data_blurred_pred_pertubarted[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()
            logit_pertubed_predicted_average = out_data_average_pred_pertubarted[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()

            # Probabilities
            pred_probabilities = torch.softmax(out_data_pred_pertubarted, dim=1)
            pred_probabilities_blurred = torch.softmax(out_data_blurred_pred_pertubarted, dim=1)
            pred_probabilities_average = torch.softmax(out_data_average_pred_pertubarted, dim=1)

            prob_pertubed_predicted = pred_probabilities[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()
            prob_pertubed_predicted_blurred = pred_probabilities_blurred[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()
            prob_pertubed_predicted_average = pred_probabilities_average[
                torch.arange(out_data_pred_pertubarted.size(0)), pred_class
            ].data.cpu().numpy()

            pred_prob = pred_probabilities.data.max(1, keepdim=True)[0].squeeze(1)

            pred_class_pertubtated = out_data_pred_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)
            pred_class_pertubtated_blur = out_data_blurred_pred_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)
            pred_class_pertubtated_average = out_data_average_pred_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)

            diff = (pred_prob - pred_org_prob).data.cpu().numpy()
            prob_diff_pertub[i, perturb_index:perturb_index + len(diff)] = diff

            pred_logit = out_data_pred_pertubarted.data.max(1, keepdim=True)[0].squeeze(1)
            diff = (pred_logit - pred_org_logit).data.cpu().numpy()
            logit_diff_pertub[i, perturb_index:perturb_index + len(diff)] = diff

            target_class = out_data_target_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)
            target_class_blurred = out_data_blurred_target_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)
            target_class_average = out_data_average_target_pertubarted.data.max(1, keepdim=True)[1].squeeze(1)

            temp = (target == target_class).type(target.type()).data.cpu().numpy()
            tempBlurred = (target == target_class_blurred).type(target.type()).data.cpu().numpy()
            tempAverage = (target == target_class_average).type(target.type()).data.cpu().numpy()

            isCorrectOnInitPred = (pred_class == pred_class_pertubtated).type(target.type()).data.cpu().numpy()
            isCorrectOnInitPredBlurred = (pred_class == pred_class_pertubtated_blur).type(target.type()).data.cpu().numpy()
            isCorrectOnInitPredAverage = (pred_class == pred_class_pertubtated_average).type(target.type()).data.cpu().numpy()

            isCorrect = temp
            isCorrectBlurred = tempBlurred
            isCorrectAverage = tempAverage

            num_correct_pertub[i, perturb_index:perturb_index + len(temp)] = temp

            probs_pertub = torch.softmax(out_data_pred_pertubarted, dim=1)
            target_probs = torch.gather(probs_pertub, 1, target[:, None])[:, 0]
            second_probs = probs_pertub.data.topk(2, dim=1)[0][:, 1]
            temp = torch.log(target_probs / second_probs).data.cpu().numpy()
            dissimilarity_pertub[i, perturb_index:perturb_index + len(temp)] = temp

            correctence_top_precentage[i, perturb_index:perturb_index + len(temp)] = isCorrectOnInitPred
            correctence_top_precentage_blurred[i, perturb_index:perturb_index + len(temp)] = isCorrectOnInitPredBlurred
            correctence_top_precentage_averaged[i, perturb_index:perturb_index + len(temp)] = isCorrectOnInitPredAverage

            correctence_target_precentage[i, perturb_index:perturb_index + len(temp)] = isCorrect
            correctence_target_precentage_blurred[i, perturb_index:perturb_index + len(temp)] = isCorrectBlurred
            correctence_target_precentage_averaged[i, perturb_index:perturb_index + len(temp)] = isCorrectAverage

            logit_pertubed_ARR[i, perturb_index:perturb_index + len(temp)] = logit_pertubed_predicted
            probability_pertubed_ARR[i, perturb_index:perturb_index + len(temp)] = prob_pertubed_predicted

            logit_pertubed_blurred_ARR[i, perturb_index:perturb_index + len(temp)] = logit_pertubed_predicted_blurred
            probability_pertubed_blurred_ARR[i, perturb_index:perturb_index + len(temp)] = prob_pertubed_predicted_blurred

            logit_pertubed_averaged_ARR[i, perturb_index:perturb_index + len(temp)] = logit_pertubed_predicted_average
            probability_pertubed_averaged_ARR[i, perturb_index:perturb_index + len(temp)] = prob_pertubed_predicted_average

        model_index += len(target)
        perturb_index += len(target)

    # ---- Compute AUCs ----
    op1, op2 = 'target', 'top'
    final_res = {}

    res_target = calc_auc(perturbation_steps, correctence_target_precentage, op1, exp_name)
    res_top = calc_auc(perturbation_steps, correctence_top_precentage, op2, exp_name)
    res_target_blur = calc_auc(perturbation_steps, correctence_target_precentage_blurred,
                               f'{op1}_blur', exp_name)
    res_top_blur = calc_auc(perturbation_steps, correctence_top_precentage_blurred,
                            f'{op2}_blur', exp_name)
    res_target_avg = calc_auc(perturbation_steps, correctence_target_precentage_averaged,
                              f'{op1}_average', exp_name)
    res_top_avg = calc_auc(perturbation_steps, correctence_top_precentage_averaged,
                           f'{op2}_average', exp_name)

    final_res_binary = {**res_target, **res_top, **res_target_blur, **res_top_blur,
                        **res_target_avg, **res_top_avg}

    logits = calc_auc(perturbation_steps, logit_pertubed_ARR, 'logits', exp_name)
    confidece = calc_auc(perturbation_steps, probability_pertubed_ARR, 'probalities', exp_name)
    logits_blur = calc_auc(perturbation_steps, logit_pertubed_blurred_ARR, 'logits_blur', exp_name)
    confidece_blur = calc_auc(perturbation_steps, probability_pertubed_blurred_ARR,
                              'probalities_blur', exp_name)
    logits_average = calc_auc(perturbation_steps, logit_pertubed_averaged_ARR,
                              'logits_average', exp_name)
    confidece_average = calc_auc(perturbation_steps, probability_pertubed_averaged_ARR,
                                 'probalities_average', exp_name)

    final_res_logits = {**logits, **confidece, **logits_blur, **confidece_blur,
                        **logits_average, **confidece_average}
    final_res = {**final_res_binary, **final_res_logits}

    if args.output_dir:
        update_json(os.path.join(args.output_dir, 'pert_results.json'), final_res)

    return final_res


def setup_and_evaluate_perturbations(args, neg=0):
    """Set up models/data and run perturbation evaluation.

    Corresponds to the __main__ block of generate_perturbations.py.
    """
    args.neg = neg
    print(f"[workflow] Evaluating perturbations for method={args.method}, neg={neg}...")

    config.set_components_custom_lrp(args, gridSearch=args.grid)

    # Resolve working path
    base_path = os.path.dirname(os.path.abspath(__file__)) + '/'
    work_path = args.work_env if args.work_env else base_path
    os.makedirs(os.path.join(work_path, 'experiments'), exist_ok=True)
    os.makedirs(os.path.join(work_path, 'experiments/perturbations'), exist_ok=True)

    exp_name = args.method
    exp_name += '_neg' if args.neg else '_pos'
    print(f"Starting Experiment: {exp_name}")

    if args.vis_class == 'index':
        args.runs_dir = os.path.join(
            work_path, 'experiments/perturbations',
            f'{exp_name}/{args.vis_class}_{args.class_id}')
    else:
        ablation_fold = 'ablation' if args.is_ablation else 'not_ablation'
        args.runs_dir = os.path.join(
            work_path, 'experiments/perturbations',
            f'{exp_name}/{args.vis_class}/{ablation_fold}')

    if args.wrong:
        args.runs_dir += '_wrong'

    experiments = sorted(glob.glob(os.path.join(args.runs_dir, 'experiment_*')))
    experiment_id = int(experiments[-1].split('_')[-1]) + 1 if experiments else 0
    args.experiment_dir = os.path.join(args.runs_dir, f'experiment_{experiment_id}')
    os.makedirs(args.experiment_dir, exist_ok=True)

    cuda_avail = torch.cuda.is_available()
    device = torch.device('cuda' if cuda_avail else 'cpu')

    # Locate visualization results
    if args.vis_class == 'index':
        vis_method_dir = os.path.join(
            work_path, 'visualizations',
            f'{args.method}/{args.vis_class}_{args.class_id}')
    else:
        ablation_fold = 'ablation' if args.is_ablation else 'not_ablation'
        vis_method_dir = os.path.join(
            work_path, 'visualizations',
            f'{args.method}/{args.vis_class}/{ablation_fold}')

    imagenet_ds = ImagenetResults(vis_method_dir)

    # Model
    if args.model is not None:
        if args.data_set == 'IMNET100':
            args.nb_classes = 100
        else:
            args.nb_classes = 1000
        model = model_env(pretrained=False, args=args, hooks=True)
        checkpoint = torch.load(args.model, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
        model.to(device)
    else:
        exit(1)

    model.eval()

    sample_loader = torch.utils.data.DataLoader(
        imagenet_ds,
        batch_size=args.batch_size,
        num_workers=1,
        drop_last=False,
        shuffle=False,
    )

    result = run_perturbation_evaluation(
        args, imagenet_ds, device, model, sample_loader, exp_name)
    print(f"[workflow] Perturbation evaluation complete: {exp_name}")
    return result


# ---------------------------------------------------------------------------
# Single-method orchestrator (from evaluate_perturbations.py)
# ---------------------------------------------------------------------------

def run_single_method(args):
    """Run visualization + perturbation evaluation for one method.

    Corresponds to the __main__ block of evaluate_perturbations.py.
    """
    print(f"[workflow] === Running single method: {args.method} ===")

    # Validate work_env
    if 'work_env' not in args.work_env:
        print("ERROR: work_env term must be included in your --work-env arg")
        exit(1)

    os.makedirs(args.work_env, exist_ok=True)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Generate visualizations
    if not args.pass_vis:
        setup_and_generate_visualizations(args)

    # Step 2: Run perturbation evaluation (positive / negative / both)
    setup_and_evaluate_perturbations(args, neg=args.neg)

    if args.both:
        setup_and_evaluate_perturbations(args, neg=1 - args.neg)

    # Step 3: Clean up work env
    if args.work_env:
        shutil.rmtree(args.work_env, ignore_errors=True)

    print(f"[workflow] === Done: {args.method} ===")


# ---------------------------------------------------------------------------
# Top-level orchestrator (from analyze_pert_results.py)
# ---------------------------------------------------------------------------

def run_perturbations(args):
    """Set up directories and invoke the single-method pipeline.

    Corresponds to run_perturbations() in analyze_pert_results.py.
    """
    pert_results_dir = f'pert_results_tiny/{args.method}_random' ###############################################################
    os.makedirs(pert_results_dir, exist_ok=True)
    args.output_dir = pert_results_dir
    args.work_env = f'{pert_results_dir}/work_env/'

    run_single_method(args)


def run_perturbations_env(args):
    """Run perturbation pipeline for multiple LRP methods.

    Corresponds to run_perturbations_env() in analyze_pert_results.py.
    """
    args.variant = 'basic'
    for method in [
        #'custom_lrp',
        #'full_lrp_GammaLinear_POS_ENC_gammaConv',
        'full_lrp_GammaLinear_gammaConv',
                   ]:
        args.method = method
        run_perturbations(args)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = parse_args()

    # Apply global configuration
    config.get_config(args, skip_further_testing=True, get_epochs_to_perturbate=True)

    args.check_all = True
    args.both = True
    if args.check_all:
        run_perturbations_env(args)
    else:
        run_perturbations(args)
