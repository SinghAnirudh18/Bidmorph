import os
import uuid
import sys
import pickle
import io
import numpy as np
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Setup paths for oil module imports
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "oil"))
sys.path.insert(0, str(ROOT_DIR / "oil" / "online"))

import torch
import stable_baselines3.common.save_util

# Monkeypatch torch.load to avoid PytorchStreamReader failures on Windows zip files
original_load = torch.load
def custom_load(f, *args, **kwargs):
    if hasattr(f, 'read') and not isinstance(f, io.BytesIO):
        f = io.BytesIO(f.read())
    return original_load(f, *args, **kwargs)

torch.load = custom_load
stable_baselines3.common.save_util.th.load = custom_load

from stable_baselines3 import PPO

load_dotenv()

app = FastAPI(title="BidMorph MVP")

# Load the pretrained OIL model and normalization stats globally at startup
MODEL_PATH = str(ROOT_DIR / "oil" / "pretrained" / "oil_seed_1_oracle_upgrade_dense_dataset" / "rl_model_10000000_steps.zip")
VECNORM_PATH = str(ROOT_DIR / "oil" / "pretrained" / "oil_seed_1_oracle_upgrade_dense_dataset" / "rl_model_vecnormalize_10000000_steps.pkl")

print(f"Loading OIL PPO model from {MODEL_PATH}...")
model = PPO.load(
    MODEL_PATH,
    custom_objects={
        "learning_rate": 0.0003,
        "lr_schedule": lambda _: 0.0003,
        "clip_range": lambda _: 0.2,
    }
)

with open(VECNORM_PATH, "rb") as f:
    vn = pickle.load(f)

# CAIG Model Setup (Local MLLM & Stable Diffusion Pipeline Integration)
# Download link: https://github.com/JD-GenX/CAIG
# MLLM model weights link: https://huggingface.co/Chenguoz/CAIG-Prompt-Model-Pre-trained
CAIG_MODEL_DIR = str(ROOT_DIR / "caig" / "Prompt_Model")
caig_model = None
caig_tokenizer = None
sd_pipeline = None

USE_LOCAL_CAIG = False
if os.path.exists(CAIG_MODEL_DIR):
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from diffusers import StableDiffusionXLPipeline
        
        print(f"Loading local CAIG prompt model from {CAIG_MODEL_DIR}...")
        # Note: You can customize these classes depending on CAIG implementation:
        # e.g., LlavaLlamaForCausalLM or standard AutoModelForCausalLM
        caig_tokenizer = AutoTokenizer.from_pretrained(CAIG_MODEL_DIR, use_fast=False)
        caig_model = AutoModelForCausalLM.from_pretrained(
            CAIG_MODEL_DIR, 
            torch_dtype=torch.float16, 
            low_cpu_mem_usage=True
        ).cuda()
        
        # Load local SDXL pipeline to run diffusion generation using optimized prompts
        print("Loading local Stable Diffusion XL pipeline...")
        sd_pipeline = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            use_safetensors=True
        ).to("cuda")
        
        USE_LOCAL_CAIG = True
    except Exception as e:
        print(f"Failed to load local CAIG pipeline (falling back to Hugging Face API): {e}")
else:
    print("Local CAIG model weights not found. Running with Hugging Face Serverless fallback.")

HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(api_key=HF_TOKEN)

Path("generated").mkdir(exist_ok=True)

#################################
# MODELS
#################################

class BidRequest(BaseModel):
    product_name: str
    product_description: str
    target_audience: str
    budget_remaining: float = 100.0
    historical_ctr: float = 0.05

#################################
# OIL REAL MODEL PREDICTION
#################################

OBS_KEYS = [
    "time_left", "budget_left", "budget", "cpa", "category",
    "historical_bid_mean", "last_bid_mean", "last_three_bid_mean",
    "least_winning_cost_mean", "last_least_winning_cost_mean", "last_three_least_winning_cost_mean",
    "least_winning_cost_10_pct", "last_least_winning_cost_10_pct", "last_three_least_winning_cost_10_pct",
    "least_winning_cost_01_pct", "last_least_winning_cost_01_pct", "last_three_least_winning_cost_01_pct",
    "pvalues_mean", "conversion_mean", "bid_success_mean",
    "last_pvalues_mean", "last_three_pvalues_mean", "last_conversion_mean", "last_three_conversion_mean",
    "last_bid_success", "last_three_bid_success_mean",
    "historical_successful_bid_position_mean", "last_successful_bid_position_mean", "last_three_successful_bid_position_mean",
    "historical_cost_mean", "last_cost_mean", "last_three_cost_mean",
    "historical_cost_slot_1_mean", "last_cost_slot_1_mean", "last_three_cost_slot_1_mean",
    "historical_cost_slot_2_mean", "last_cost_slot_2_mean", "last_three_cost_slot_2_mean",
    "historical_cost_slot_3_mean", "last_cost_slot_3_mean", "last_three_cost_slot_3_mean",
    "historical_bid_over_lwc_mean", "last_bid_over_lwc_mean", "last_three_bid_over_lwc_mean",
    "historical_pv_over_lwc_mean", "last_pv_over_lwc_mean", "last_three_pv_over_lwc_mean",
    "historical_pv_over_lwc_90_pct", "last_pv_over_lwc_90_pct", "last_three_pv_over_lwc_90_pct",
    "historical_pv_over_lwc_99_pct", "last_pv_over_lwc_99_pct", "last_three_pv_over_lwc_99_pct",
    "current_pvalues_mean", "current_pvalues_90_pct", "current_pvalues_99_pct",
    "current_pv_num", "last_pv_num", "last_three_pv_num", "pv_num_total"
]

def predict_bid(req):
    historical_ctr = req.historical_ctr
    budget_remaining = req.budget_remaining
    target_cpa = 10.0
    
    # Construct state dictionary
    state_dict = {
        "time_left": 0.5,
        "budget_left": min(budget_remaining / 100.0, 1.0),
        "budget": 100.0,
        "cpa": target_cpa,
        "category": 1.0,
        
        "current_pvalues_mean": historical_ctr,
        "current_pvalues_90_pct": historical_ctr,
        "current_pvalues_99_pct": historical_ctr,
        "pvalues_mean": historical_ctr,
        "last_pvalues_mean": historical_ctr,
        "last_three_pvalues_mean": historical_ctr,
        
        "historical_bid_mean": 0.5,
        "last_bid_mean": 0.5,
        "last_three_bid_mean": 0.5,
        
        "least_winning_cost_mean": 0.1,
        "last_least_winning_cost_mean": 0.1,
        "last_three_least_winning_cost_mean": 0.1,
        "least_winning_cost_10_pct": 0.1,
        "last_least_winning_cost_10_pct": 0.1,
        "last_three_least_winning_cost_10_pct": 0.1,
        "least_winning_cost_01_pct": 0.1,
        "last_least_winning_cost_01_pct": 0.1,
        "last_three_least_winning_cost_01_pct": 0.1,
        
        "conversion_mean": historical_ctr,
        "last_conversion_mean": historical_ctr,
        "last_three_conversion_mean": historical_ctr,
        
        "bid_success_mean": 0.5,
        "last_bid_success": 0.5,
        "last_three_bid_success_mean": 0.5,
        
        "historical_successful_bid_position_mean": 1.0,
        "last_successful_bid_position_mean": 1.0,
        "last_three_successful_bid_position_mean": 1.0,
        
        "historical_cost_mean": 0.1,
        "last_cost_mean": 0.1,
        "last_three_cost_mean": 0.1,
        
        "historical_cost_slot_1_mean": 0.1,
        "last_cost_slot_1_mean": 0.1,
        "last_three_cost_slot_1_mean": 0.1,
        "historical_cost_slot_2_mean": 0.1,
        "last_cost_slot_2_mean": 0.1,
        "last_three_cost_slot_2_mean": 0.1,
        "historical_cost_slot_3_mean": 0.1,
        "last_cost_slot_3_mean": 0.1,
        "last_three_cost_slot_3_mean": 0.1,
        
        "historical_bid_over_lwc_mean": 5.0,
        "last_bid_over_lwc_mean": 5.0,
        "last_three_bid_over_lwc_mean": 5.0,
        
        "historical_pv_over_lwc_mean": 0.5,
        "last_pv_over_lwc_mean": 0.5,
        "last_three_pv_over_lwc_mean": 0.5,
        "historical_pv_over_lwc_90_pct": 0.5,
        "last_pv_over_lwc_90_pct": 0.5,
        "last_three_pv_over_lwc_90_pct": 0.5,
        "historical_pv_over_lwc_99_pct": 0.5,
        "last_pv_over_lwc_99_pct": 0.5,
        "last_three_pv_over_lwc_99_pct": 0.5,
        
        "current_pv_num": 1.0,
        "last_pv_num": 1.0,
        "last_three_pv_num": 3.0,
        "pv_num_total": 100.0
    }
    
    for k in OBS_KEYS:
        if k not in state_dict:
            state_dict[k] = 0.0
            
    state_vec = np.array([state_dict[key] for key in OBS_KEYS], dtype=np.float32)
    
    state = np.zeros((1, 62), dtype=np.float32)
    state[0, 0] = historical_ctr
    state[0, 1] = 0.01
    state[0, 2:] = state_vec
    
    norm_obs = vn.normalize_obs(state)
    action, _ = model.predict(norm_obs, deterministic=True)
    action_val = action[0][0]
    
    bid_price = np.exp(action_val) * historical_ctr * target_cpa
    bid_price = round(float(bid_price), 2)
    
    confidence = min(
        0.95,
        0.5 + req.historical_ctr
    )
    
    return bid_price, confidence

#################################
# PROMPT BUILDER
#################################

def build_prompt(req):
    return f"""
Professional commercial advertisement.

Product:
{req.product_name}

Description:
{req.product_description}

Target Audience:
{req.target_audience}

Modern marketing poster.
Premium branding.
Professional studio lighting.
Ecommerce advertisement.
Ultra detailed.
4k quality.
"""

#################################
# CAIG LOCAL INFERENCE PIPELINE
#################################

def caig_generate_prompt(product_name, product_description, target_audience):
    """
    Simulates or executes CAIG's Multimodal LLM prompt generation.
    It takes product parameters and target audience to yield a CTR-optimized visual prompt.
    """
    if USE_LOCAL_CAIG:
        # Construct template query matching the CAIG MLLM input format
        input_text = (
            f"Product Name: {product_name}\n"
            f"Product Description: {product_description}\n"
            f"Target Audience: {target_audience}\n"
            "Generate a CTR-optimized visual marketing prompt detailing composition, texture, and studio lighting."
        )
        # Tokenize and run MLLM forward pass to generate prompt
        inputs = caig_tokenizer([input_text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            output_ids = caig_model.generate(**inputs, max_new_tokens=128)
        optimized_prompt = caig_tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return optimized_prompt
    else:
        # Standard high-CTR template fallback
        return f"""
        Modern marketing poster for '{product_name}'.
        Visual description: {product_description}.
        Aesthetic: Targeting {target_audience}. Professional commercial studio photography, dynamic side-lighting, product-centric composition, extremely sharp details.
        """

#################################
# API
#################################

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/generate")
def generate(req: BidRequest):
    # 1. Bidding Recommendation via OIL (RL PPO model)
    bid_price, confidence = predict_bid(req)

    # 2. Optimized Prompt Generation via CAIG (Multimodal LLM)
    prompt = caig_generate_prompt(req.product_name, req.product_description, req.target_audience)

    # 3. Image Generation
    # Uses local SDXL model loaded through CAIG or falls back to fast Hugging Face endpoint
    if USE_LOCAL_CAIG and sd_pipeline is not None:
        image = sd_pipeline(prompt).images[0]
    else:
        # Standard fast HF endpoint fallback (~4.6 seconds)
        image = client.text_to_image(
            prompt,
            model="stabilityai/stable-diffusion-xl-base-1.0"
        )

    filename = f"{uuid.uuid4()}.png"
    filepath = f"generated/{filename}"
    image.save(filepath)

    return {
        "bid_price": bid_price,
        "confidence": confidence,
        "prompt": prompt,
        "image_path": filepath
    }