import argparse
import logging
import math
import os
import random
import sys
import time

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
sys.path.append(os.path.join(_root, "SplatFormer"))

from models.feature_predictor import FeaturePredictor

from stage4.common import (
    load_ply,
    preprocess_gaussian,
    normalize_position,
    GaussianEncoder,
    PositionEncoder,
)
from stage4.fusion import FeatureConcat
from stage4.prompts import build_train_prompt

sys.path.insert(0, os.path.join(_root, "TangoFlux"))

import yaml
import wandb
import torch
import gin
from accelerate import Accelerator
from accelerate.logging import get_logger
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import SchedulerType, get_scheduler
from tangoflux.model import TangoFlux
from tangoflux.utils import read_wav_file
import torch.nn.functional as F
from diffusers import AutoencoderOobleck

logger = get_logger(__name__)
LOSS_TYPE = "mse"


def forward_with_stage4_encoder(model, latents, encoder_hidden_states, boolean_encoder_mask, duration):
    from diffusers.training_utils import compute_density_for_timestep_sampling

    device = latents.device
    audio_seq_length = model.audio_seq_len
    bsz = latents.shape[0]

    duration_hidden_states = model.duration_emebdder(duration)

    mask_expanded = boolean_encoder_mask.unsqueeze(-1).expand_as(encoder_hidden_states)
    masked_data = torch.where(mask_expanded, encoder_hidden_states, torch.tensor(float("nan"), device=device))
    pooled = torch.nanmean(masked_data, dim=1)
    pooled_projection = model.fc(pooled)

    encoder_hidden_states = torch.cat([encoder_hidden_states, duration_hidden_states], dim=1)

    txt_ids = torch.zeros(bsz, encoder_hidden_states.shape[1], 3).to(device)
    audio_ids = (
        torch.arange(audio_seq_length).unsqueeze(0).unsqueeze(-1).repeat(bsz, 1, 3).to(device)
    )

    if model.uncondition:
        mask_indices = [k for k in range(bsz) if random.random() < 0.1]
        if len(mask_indices) > 0:
            encoder_hidden_states[mask_indices] = 0

    noise = torch.randn_like(latents)
    u = compute_density_for_timestep_sampling(
        weighting_scheme="logit_normal", batch_size=bsz, logit_mean=0, logit_std=1, mode_scale=None
    )

    indices = (u * model.noise_scheduler_copy.config.num_train_timesteps).long()
    timesteps = model.noise_scheduler_copy.timesteps[indices].to(device=latents.device)
    sigmas = model.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)

    noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise

    model_pred = model.transformer(
        hidden_states=noisy_model_input,
        encoder_hidden_states=encoder_hidden_states,
        pooled_projections=pooled_projection,
        img_ids=audio_ids,
        txt_ids=txt_ids,
        guidance=None,
        timestep=timesteps / 1000,
        return_dict=False,
    )[0]

    target = noise - latents
    if LOSS_TYPE == "mse":
        loss = torch.mean(
            ((model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
            dim=1,
        )
    else:
        loss = F.huber_loss(
            model_pred.float(),
            target.float(),
            delta=1.0,
            reduction="none",
        ).reshape(target.shape[0], -1).mean(dim=1)
    return loss.mean()


class FillGaussDataset(Dataset):
    def __init__(self, raw_dataset, num_examples=-1):
        self.samples = []
        for item in raw_dataset:
            ply_path = item.get("ply_file", "")
            contact = item.get("contact", None)

            if not ply_path or not os.path.exists(ply_path) or contact is None or len(contact) != 3:
                continue
            self.samples.append({
                "audio_path": item["location"],
                "ply_path": ply_path,
                "contact": contact,
                "duration": item["duration"],
                "striker": item.get("striker", "wood"),
                "fill_mat": item.get("fill_material", "none"),
                "fill_level": int(item.get("fill_level", 0)),
            })

        if num_examples > 0:
            self.samples = self.samples[:num_examples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        prompt = build_train_prompt({
            "striker": item["striker"],
            "fill_material": item["fill_mat"],
            "fill_level": item["fill_level"],
        })
        return {
            "audio_path": item["audio_path"],
            "ply_path": item["ply_path"],
            "contact": item["contact"],
            "duration": item["duration"],
            "prompt": prompt,
        }

    def collate_fn(self, batch):
        return (
            [item["audio_path"] for item in batch],
            [item["ply_path"] for item in batch],
            [item["contact"] for item in batch],
            [item["duration"] for item in batch],
            [item["prompt"] for item in batch],
        )


def load_stage3_checkpoint(model, gaussian_encoder, position_encoder, feature_fusion, checkpoint_path, accelerator):
    from safetensors.torch import load_file
    if not os.path.exists(checkpoint_path):
        accelerator.print(f"WARNING: Stage 3 checkpoint not found at {checkpoint_path}")
        return

    models_to_load = {
        "model_1.safetensors": model,
        "model_2.safetensors": gaussian_encoder,
        "model_3.safetensors": position_encoder,
        "model_4.safetensors": feature_fusion,
    }

    if os.path.isdir(checkpoint_path):
        for file_name, component in models_to_load.items():
            file_path = os.path.join(checkpoint_path, file_name)
            if os.path.exists(file_path):
                weights = load_file(file_path)
                component.load_state_dict(weights, strict=False)
                accelerator.print(f"Loaded {file_name} from {checkpoint_path}")
            else:
                accelerator.print(f"WARNING: {file_name} not found in {checkpoint_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the FillGauss main model")
    parser.add_argument("--num_examples", type=int, default=-1)
    parser.add_argument("--config", type=str, default="configs/fillgauss.yaml")
    parser.add_argument("--stage3_checkpoint", type=str, default="./checkpoints/stage3_init")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--lr_scheduler_type", type=SchedulerType, default="linear")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    learning_rate = args.learning_rate or float(config["training"]["learning_rate"])
    num_train_epochs = int(config["training"]["num_train_epochs"])
    per_device_batch_size = int(config["training"]["per_device_batch_size"])
    gradient_accumulation_steps = int(config["training"]["gradient_accumulation_steps"])
    output_dir = config["paths"]["output_dir"]

    accelerator = Accelerator(gradient_accumulation_steps=gradient_accumulation_steps)
    logging.basicConfig(level=logging.INFO)

    if accelerator.is_main_process:
        if output_dir is None or output_dir == "":
            output_dir = f"saved/{int(time.time())}"
        os.makedirs(f"{output_dir}/outputs", exist_ok=True)
        accelerator.project_configuration.automatic_checkpoint_naming = False
        wandb.init(project="FillGauss", settings=wandb.Settings(_disable_stats=True))

    accelerator.wait_for_everyone()

    data_files = {"train": config["paths"]["train_file"], "validation": config["paths"]["val_file"]}
    raw_datasets = load_dataset("json", data_files=data_files)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gin.parse_config_files_and_bindings(
        [os.path.join(root_dir, "SplatFormer/configs/model/ptv3.gin")],
        [f"PointTransformerV3Model.stride=({config['model']['ptv3_stride']})"],
    )

    feature_predictor = FeaturePredictor()
    gaussian_encoder = GaussianEncoder(
        feature_predictor,
        output_dim=config["model"]["text_embed_dim"],
        output_seq_len=config["model"]["audio_seq_len"],
        mode="generative",
    )
    pos_config = config["model"]["position_encoder"]
    position_encoder = PositionEncoder(
        num_frequencies=pos_config["num_frequencies"],
        input_dim=pos_config["input_dim"],
        hidden_dims=pos_config["hidden_dims"],
        output_dim=pos_config["output_dim"],
    )
    feature_fusion = FeatureConcat(embed_dim=config["model"]["text_embed_dim"])

    global LOSS_TYPE
    LOSS_TYPE = config["training"].get("loss_type", "mse")
    if accelerator.is_main_process:
        accelerator.print(f"FillGauss loss_type={LOSS_TYPE}, fusion=concat(3DGS, text, position)")

    model = TangoFlux(config=config["model"])
    vae = AutoencoderOobleck.from_pretrained("./checkpoints/stable-audio-open-1.0", subfolder="vae", low_cpu_mem_usage=False)
    for param in vae.parameters():
        param.requires_grad = False
    for param in model.text_encoder.parameters():
        param.requires_grad = False

    load_stage3_checkpoint(model, gaussian_encoder, position_encoder, feature_fusion, args.stage3_checkpoint, accelerator)

    freeze_gaussian = config["training"].get("freeze_gaussian_encoder", False)
    freeze_position = config["training"].get("freeze_position_encoder", False)

    if freeze_gaussian:
        for param in gaussian_encoder.parameters():
            param.requires_grad = False
        gaussian_encoder.eval()
        accelerator.print("Frozen Gaussian Encoder")

    if freeze_position:
        for param in position_encoder.parameters():
            param.requires_grad = False
        position_encoder.eval()
        accelerator.print("Frozen Position Encoder")

    trainable_params = list(model.transformer.parameters()) + list(model.fc.parameters()) + list(feature_fusion.parameters())
    if not freeze_gaussian:
        trainable_params += list(gaussian_encoder.parameters())
    if not freeze_position:
        trainable_params += list(position_encoder.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)

    with accelerator.main_process_first():
        train_dataset = FillGaussDataset(raw_datasets["train"], args.num_examples)
        eval_dataset = FillGaussDataset(raw_datasets["validation"], args.num_examples)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, batch_size=per_device_batch_size, collate_fn=train_dataset.collate_fn
    )
    eval_dataloader = DataLoader(
        eval_dataset, shuffle=False, batch_size=per_device_batch_size, collate_fn=eval_dataset.collate_fn
    )

    num_update_steps = math.ceil(len(train_dataloader) / gradient_accumulation_steps)
    max_train_steps = args.max_train_steps or (num_train_epochs * num_update_steps)

    lr_scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=max_train_steps * gradient_accumulation_steps
    )

    (vae, model, gaussian_encoder, position_encoder, feature_fusion, optimizer, lr_scheduler, train_dataloader, eval_dataloader) = accelerator.prepare(
        vae, model, gaussian_encoder, position_encoder, feature_fusion, optimizer, lr_scheduler, train_dataloader, eval_dataloader
    )

    length = config["training"]["max_audio_duration"]
    completed_steps = 0
    text_len = 128
    fallback_seq_len = config["model"]["audio_seq_len"] + text_len + 1

    for epoch in range(num_train_epochs):
        model.train()
        feature_fusion.train()
        if not freeze_gaussian:
            gaussian_encoder.train()
        if not freeze_position:
            position_encoder.train()
        total_loss = 0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                device = accelerator.device
                audios, ply_paths, contacts, duration, prompts = batch

                with torch.no_grad():
                    audio_list = []
                    for audio_path in audios:
                        wav = read_wav_file(audio_path, length)
                        if wav.shape[0] == 1:
                            wav = wav.repeat(2, 1)
                        audio_list.append(wav)
                    audio_input = torch.stack(audio_list).to(device)
                    audio_latent = accelerator.unwrap_model(vae).encode(audio_input).latent_dist.sample().transpose(1, 2)
                    duration_tensor = torch.clamp(torch.tensor(duration, device=device), max=length)

                    text_inputs = accelerator.unwrap_model(model).tokenizer(
                        list(prompts), padding="max_length", max_length=128, truncation=True, return_tensors="pt"
                    ).to(device)
                    text_features_batch = accelerator.unwrap_model(model).text_encoder(
                        text_inputs.input_ids, attention_mask=text_inputs.attention_mask
                    )[0]
                encoder_hidden_states_list = []
                for i, (ply_path, contact) in enumerate(zip(ply_paths, contacts)):
                    try:
                        gs_params = load_ply(ply_path)
                        normalized_gs, scaler = preprocess_gaussian(gs_params, device, return_scaler=True)
                        gaussian_features = accelerator.unwrap_model(gaussian_encoder)(normalized_gs, device)
                        normalized_contact = normalize_position(contact, scaler, device)
                        position_features = accelerator.unwrap_model(position_encoder)(normalized_contact).unsqueeze(0)
                        text_feat_single = text_features_batch[i:i + 1]
                        fused_features = accelerator.unwrap_model(feature_fusion)(
                            gaussian_features, position_features, text_features=text_feat_single
                        )
                        encoder_hidden_states_list.append(fused_features)
                    except Exception as e:
                        logger.warning(f"Error processing {ply_path}: {e}")
                        encoder_hidden_states_list.append(
                            torch.zeros(1, fallback_seq_len, config["model"]["text_embed_dim"], device=device)
                        )

                encoder_hidden_states = torch.cat(encoder_hidden_states_list, dim=0)
                boolean_encoder_mask = torch.ones(
                    encoder_hidden_states.shape[0], encoder_hidden_states.shape[1], dtype=torch.bool, device=device
                )

                loss = forward_with_stage4_encoder(model, audio_latent, encoder_hidden_states, boolean_encoder_mask, duration_tensor)
                total_loss += loss.detach().float()
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    completed_steps += 1
                optimizer.step()
                lr_scheduler.step()

                if accelerator.is_main_process and completed_steps % 10 == 0:
                    wandb.log({"train_loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]}, step=completed_steps)
                    logger.info(f"Step {completed_steps}, Loss: {loss.item()}")

        if accelerator.is_main_process and epoch == num_train_epochs - 1:
            accelerator.save_state(f"{output_dir}/epoch_{epoch + 1}")


if __name__ == "__main__":
    main()
