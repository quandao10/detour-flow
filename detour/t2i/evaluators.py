"""GenEval and DPG-Bench scorers for T2I evaluation.

Both come from an external evaluation harness, so that the scores match the published baselines: set
T2I_EVAL_SRC to a directory holding eval/geneval.py and eval/dpgbench.py, which expose GenEvalEvaluator
and DPGEvaluator around the geneval_evaluator / dpg_evaluator packages of
github.com/nanovisionx/nanogen-evals. Nothing else in this repository needs them.

Transformers 5.20 dropped PreTrainedModel.invert_attention_mask, which the mPLUG model of dpg_evaluator
calls; the transformers 4.x implementation is restored below.
"""
import importlib.util
import os

import torch
from transformers.modeling_utils import PreTrainedModel

EVAL_SRC = os.environ.get('T2I_EVAL_SRC', '')   # directory with eval/geneval.py and eval/dpgbench.py

if not hasattr(PreTrainedModel, 'invert_attention_mask'):
    def _invert_attention_mask(self, encoder_attention_mask):
        if encoder_attention_mask.dim() == 3:
            ext = encoder_attention_mask[:, None, :, :]
        else:
            ext = encoder_attention_mask[:, None, None, :]
        ext = ext.to(dtype=self.dtype)
        return (1.0 - ext) * torch.finfo(self.dtype).min
    PreTrainedModel.invert_attention_mask = _invert_attention_mask


def _patch_geneval_color():
    """GenEval's color check builds a DataLoader(num_workers=1) per image and object, i.e. forks a worker from the
    (~120 GB) training process every time; rank 0 spent most of the 25k evaluation there while the other ranks waited.
    Same crops, same batches of 16, same CLIP call, just without the worker process."""
    from geneval_evaluator import evaluator as ge, utils as gu
    if getattr(ge._color_classification, '_inproc', False):
        return

    def _color_classification(image, bboxes, classname, models, device, options, color_classifiers):
        clip_model, clip_processor = models['clip_model'], models['clip_processor']
        if classname not in color_classifiers:
            color_classifiers[classname] = gu._zero_shot_classifier(
                gu.COLORS, [f"a photo of a {{c}} {classname}", f"a photo of a {{c}}-colored {classname}",
                            "a photo of a {c} object"], clip_model, clip_processor, device)
        crops = gu.ImageCrops(image, bboxes, options)
        batches = [[crops[j] for j in range(i, min(i + 16, len(crops)))] for i in range(0, len(crops), 16)]
        pred = gu._run_classification(color_classifiers[classname], batches, clip_model, clip_processor, device)
        return [gu.COLORS[index.item()] for index in pred.argmax(1)]

    _color_classification._inproc = True
    ge._color_classification = _color_classification


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def geneval_prompts():
    from geneval_evaluator import fetch_metadata
    return list(fetch_metadata().keys())


def dpg_prompts():
    from dpg_evaluator import load_prompt2id
    return list(load_prompt2id().keys())


def build(name, device='cuda'):
    """name 'geneval' or 'dpg' -> evaluator with compute_batch_scores(images uint8 [N, H, W, 3], prompts) -> [N]."""
    if not EVAL_SRC:
        raise RuntimeError('set T2I_EVAL_SRC to the evaluation harness (see the module docstring)')
    if name == 'geneval':
        _patch_geneval_color()
        return _load('t2i_geneval', os.path.join(EVAL_SRC, 'eval/geneval.py')).GenEvalEvaluator(device=device)
    if name == 'dpg':
        return _load('t2i_dpg', os.path.join(EVAL_SRC, 'eval/dpgbench.py')).DPGEvaluator(device=device)
    raise ValueError(name)
