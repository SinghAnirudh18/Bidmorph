# BidMorph: AI-Powered Ad Generation + Bid Optimization

Welcome to **BidMorph**, an end-to-end framework merging advanced real-time bidding optimization with CTR-driven advertising image generation. 

BidMorph leverages two core frameworks:
1. **OIL (Oracle Imitation Learning)**: A reinforcement learning agent that optimizes bid prices in real-time auctions based on campaign history and conversion probability.
2. **CAIG (CTR-Driven Advertising Image Generation)**: A multimodal large language model architecture designed to generate and optimize visual marketing prompts to maximize Click-Through Rate (CTR) and user engagement.

---

## 🚀 Model Merging & Scaling Philosophy

In advertising platforms, success relies on two pillars: **bidding efficiency** (how much you pay) and **creativity/relevance** (how many users click).

By merging **OIL** and **CAIG**, we close the feedback loop:
- **OIL (Smaller Model - RL Policy)**: Learns from auction dynamics to adjust bid prices dynamically based on the remaining budget and expected conversion values.
- **CAIG (Larger Model - MLLM & Diffusion)**: Infers the semantic and visual aspects that attract clicks. It uses a Multimodal LLM to construct CTR-optimal prompts and generates high-fidelity images using Stable Diffusion.

> [!TIP]
> **Scaling Principle**: Larger visual/prompt models (like CAIG) capture complex multimodal relations better, resulting in significantly higher CTR and more cohesive visual designs. Meanwhile, the lightweight RL model (OIL) allows extremely fast inference for real-time bid adjustments.

---

## 🛠️ Installation & Environment Setup

We recommend setting up two separate Conda environments to avoid package conflicts between the reinforcement learning modules (OIL) and the multimodal LLM packages (CAIG).

### 1. OIL (Oracle Imitation Learning) Setup

The OIL agent requires `stable-baselines3`, `gymnasium`, and custom env configurations.

```bash
# Create conda environment for OIL
conda create -n oil python=3.9.12 pip=23.0.1
conda activate oil

# Install dependencies
cd oil
pip install -r requirements.txt
```

#### OIL Pre-trained Model Checkpoint
- **Checkpoints Path**: `oil/pretrained/`
- **Official Repository**: [AlbertoSilvioChiappa/OIL GitHub](https://github.com/AlbertoSilvioChiappa/OIL)

---

### 2. CAIG (CTR-Driven Advertising Image Generation) Setup

CAIG is powered by a Multimodal Large Language Model (MLLM) and Stable Diffusion.

```bash
# Create conda environment for CAIG
conda create -n caig python==3.8.20
conda activate caig

# Install PyTorch with CUDA 11.8 support
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118

# Clone CAIG repository and install requirements
git clone https://github.com/Chenguoz/CAIG.git
cd CAIG
pip install -r requirements.txt
```

#### CAIG Pre-trained Model Downloads
- **Official Codebase**: [JD-GenX/CAIG GitHub](https://github.com/JD-GenX/CAIG) or [Chenguoz/CAIG GitHub](https://github.com/Chenguoz/CAIG)
- **Pre-trained Prompt Model (Hugging Face)**: [Chenguoz/CAIG-Prompt-Model-Pre-trained](https://huggingface.co/Chenguoz/CAIG-Prompt-Model-Pre-trained)
- **Reward Model Public Dataset**: [Chenguoz/CAIG-Reward-Model-Public-Test-Dataset](https://huggingface.co/datasets/Chenguoz/CAIG-Reward-Model-Public-Test-Dataset)

> [!IMPORTANT]
> **CAIG Vision Tower Configuration**:
> 1. Download the pre-trained Prompt Model and its vision tower.
> 2. Extract both directories.
> 3. Edit `config.json` inside the Prompt Model folder to update the `mm_vision_tower` key to point to the local path of your downloaded vision tower.

---

## 💻 Sample Integration Code

To see how these two models merge in production, refer to [app.py](file:///c:/Users/under/Desktop/projects/Summer/epsilon/try-nw/app.py). 

During request handling:
1. **OIL (RL)** processes the budget and CTR info to output the recommended bid price.
2. **CAIG (MLLM)** accepts the product metadata and target audience to optimize the prompt for maximum click probability, which is then fed into a local Stable Diffusion pipeline to generate the ad image.
