import json
import os
import sys

import gin
import numpy as np
import torch
import torchaudio
import yaml
from diffusers import AutoencoderOobleck
from safetensors.torch import load_file
from tqdm import tqdm

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_stage4_dir = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.normpath(p) != os.path.normpath(_stage4_dir)]
sys.path.insert(0, _root)
sys.path.append(os.path.join(_root, "SplatFormer"))

from models.feature_predictor import FeaturePredictor
from stage4.common import (
    load_ply,
    preprocess_gaussian,
    normalize_position,
    GaussianEncoder,
    PositionEncoder,
    retrieve_timesteps,
)
from stage4.fusion import FeatureConcat
from stage4.prompts import build_infer_prompt

sys.path.insert(0, os.path.join(_root, "TangoFlux"))
from tangoflux.model import TangoFlux


class FillGaussInference:
    def __init__(self, model_path, config_path="./configs/fillgauss.yaml", device="cuda"):
        self.device = device
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.config = config

        gin.parse_config_files_and_bindings(
            [os.path.join(_root, "SplatFormer/configs/model/ptv3.gin")],
            [f"PointTransformerV3Model.stride=({config['model']['ptv3_stride']})"],
        )

        self.gaussian_encoder = GaussianEncoder(
            FeaturePredictor(),
            output_dim=config["model"]["text_embed_dim"],
            output_seq_len=config["model"]["audio_seq_len"],
            mode="generative",
        )
        pos_cfg = config["model"]["position_encoder"]
        self.position_encoder = PositionEncoder(
            num_frequencies=pos_cfg["num_frequencies"],
            input_dim=pos_cfg["input_dim"],
            hidden_dims=pos_cfg["hidden_dims"],
            output_dim=pos_cfg["output_dim"],
        )
        self.feature_fusion = FeatureConcat(embed_dim=config["model"]["text_embed_dim"])

        self.model = TangoFlux(config=config["model"])
        self.vae = AutoencoderOobleck.from_pretrained(
            "./checkpoints/stable-audio-open-1.0", subfolder="vae", low_cpu_mem_usage=False
        )

        self._load_checkpoint(model_path)
        for module in [self.model, self.gaussian_encoder, self.position_encoder, self.feature_fusion, self.vae]:
            module.to(device).eval()

    def _load_checkpoint(self, model_path):
        if os.path.isdir(model_path):
            models = {
                "model_1.safetensors": self.model,
                "model_2.safetensors": self.gaussian_encoder,
                "model_3.safetensors": self.position_encoder,
                "model_4.safetensors": self.feature_fusion,
            }
            for file_name, component in models.items():
                file_path = os.path.join(model_path, file_name)
                if os.path.exists(file_path):
                    component.load_state_dict(load_file(file_path), strict=False)
                    print(f"Loaded {file_name}")

    @torch.no_grad()
    def generate(
        self,
        ply_path,
        position,
        striker="wood",
        fill_material="rice",
        fill_level=2,
        duration=2.0,
        steps=50,
        seed=0,
        record=None,
    ):
        torch.manual_seed(seed)

        gs_params = load_ply(ply_path)
        normalized_gs, scaler = preprocess_gaussian(gs_params, self.device, return_scaler=True)
        normalized_position = normalize_position(position, scaler, self.device)

        gaussian_features = self.gaussian_encoder(normalized_gs, self.device)
        position_features = self.position_encoder(
            torch.tensor(normalized_position, dtype=torch.float32, device=self.device)
        ).unsqueeze(0)

        rec = record or {
            "striker": striker,
            "fill_material": fill_material,
            "fill_level": fill_level,
        }
        prompt = build_infer_prompt(rec)

        text_inputs = self.model.tokenizer(
            [prompt], padding="max_length", max_length=128, truncation=True, return_tensors="pt"
        ).to(self.device)
        text_features = self.model.text_encoder(
            text_inputs.input_ids, attention_mask=text_inputs.attention_mask
        )[0]

        encoder_hidden_states = self.feature_fusion(
            gaussian_features, position_features, text_features=text_features
        )

        duration_tensor = torch.tensor([duration], device=self.device)
        duration_hidden_states = self.model.duration_emebdder(duration_tensor)

        pooled = torch.nanmean(encoder_hidden_states, dim=1)
        pooled_projection = self.model.fc(pooled)
        encoder_hidden_states = torch.cat([encoder_hidden_states, duration_hidden_states], dim=1)

        sigmas = np.linspace(1.0, 1 / steps, steps)
        timesteps, steps = retrieve_timesteps(self.model.noise_scheduler, steps, self.device, sigmas=sigmas)

        latents = torch.randn(1, self.model.audio_seq_len, 64, device=self.device)
        txt_ids = torch.zeros(1, encoder_hidden_states.shape[1], 3, device=self.device)
        audio_ids = torch.arange(self.model.audio_seq_len).unsqueeze(0).unsqueeze(-1).repeat(1, 1, 3).to(self.device)

        for t in timesteps:
            noise_pred = self.model.transformer(
                hidden_states=latents,
                timestep=torch.tensor([t / 1000], device=self.device),
                pooled_projections=pooled_projection,
                encoder_hidden_states=encoder_hidden_states,
                txt_ids=txt_ids,
                img_ids=audio_ids,
                return_dict=False,
            )[0]
            latents = self.model.noise_scheduler.step(noise_pred, t, latents).prev_sample

        wave = self.vae.decode(latents.transpose(2, 1)).sample.cpu()[0]
        return wave[:, :int(duration * self.vae.config.sampling_rate)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FillGauss main-model inference")
    parser.add_argument("--model_path", type=str, default="./checkpoints/fillgauss/epoch_80")
    parser.add_argument("--config", type=str, default="./configs/fillgauss.yaml")
    parser.add_argument("--input", type=str, default="./data/inside-fill/inside_val_object.json")
    parser.add_argument("--output_dir", type=str, default="./outputs/inference/fillgauss")
    parser.add_argument("--position", type=str, default=None)
    parser.add_argument("--striker", type=str, default="wood", choices=["wood", "steel", "plastic"])
    parser.add_argument("--fill_material", type=str, default="rice", choices=["none", "rice", "water"])
    parser.add_argument("--fill_level", type=int, default=2, choices=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    inference = FillGaussInference(model_path=args.model_path, config_path=args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.input.endswith(".ply"):
        pos = [float(x) for x in args.position.split(",")]
        audio = inference.generate(
            args.input, pos, striker=args.striker, fill_material=args.fill_material, fill_level=args.fill_level
        )
        torchaudio.save(os.path.join(args.output_dir, "output.wav"), audio, 44100)
    else:
        with open(args.input, "r") as f:
            data = json.load(f)
        for item in tqdm(data, total=len(data)):
            audio = inference.generate(
                item["ply_file"],
                item["contact"],
                striker=item.get("striker", "wood"),
                fill_material=item.get("fill_material", "rice"),
                fill_level=item.get("fill_level", 0),
                record=item,
            )
            obj_id = item["location"].split("/")[3]
            base_name = os.path.basename(item["location"])
            save_path = os.path.join(args.output_dir, f"{obj_id}_{base_name}")
            torchaudio.save(save_path, audio, 44100)
