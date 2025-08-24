#!/usr/bin/env python3
"""
Script para executar o modelo Stable Diffusion
Baseado no demo.ipynb
"""

import sys
import os
sys.path.append('sd')

import model_loader
import pipeline
from PIL import Image
from pathlib import Path
from transformers import CLIPTokenizer
import torch

def main():
    # Configuração do dispositivo
    DEVICE = "cpu"
    ALLOW_CUDA = True  # Mude para True se tiver GPU NVIDIA
    ALLOW_MPS = False  # Mude para True se tiver GPU Apple Silicon

    if torch.cuda.is_available() and ALLOW_CUDA:
        DEVICE = "cuda"
        print("Usando GPU CUDA")
    elif (torch.has_mps or torch.backends.mps.is_available()) and ALLOW_MPS:
        DEVICE = "mps"
        print("Usando GPU Apple Silicon")
    else:
        print("Usando CPU (pode ser lento)")
    
    print(f"Dispositivo: {DEVICE}")

    # Verificar se os arquivos necessários existem
    model_file = "data/v1-5-pruned-emaonly.ckpt"
    vocab_file = "data/vocab.json"
    merges_file = "data/merges.txt"
    
    if not os.path.exists(model_file):
        print(f"ERRO: Arquivo do modelo não encontrado: {model_file}")
        print("Você precisa baixar o modelo Stable Diffusion v1.5")
        return
    
    if not os.path.exists(vocab_file) or not os.path.exists(merges_file):
        print("ERRO: Arquivos do tokenizer não encontrados")
        return

    # Carregar tokenizer e modelo
    print("Carregando tokenizer...")
    tokenizer = CLIPTokenizer(vocab_file, merges_file=merges_file)
    
    print("Carregando modelo...")
    models = model_loader.preload_models_from_standard_weights(model_file, DEVICE)
    print("Modelo carregado com sucesso!")

    # Configurações de geração
    prompt = "Um gato esticando no chão, altamente detalhado, ultra nítido, cinematográfico, lente 100mm, resolução 8k."
    uncond_prompt = ""  # Prompt negativo
    do_cfg = True
    cfg_scale = 8  # min: 1, max: 14

    # Configurações do sampler
    sampler = "ddpm"
    num_inference_steps = 50
    seed = 42

    # Configurações de imagem para imagem (opcional)
    input_image = None
    strength = 0.9

    print(f"Gerando imagem com prompt: '{prompt}'")
    print(f"Passos de inferência: {num_inference_steps}")
    print(f"Seed: {seed}")

    # Gerar imagem
    output_image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=input_image,
        strength=strength,
        do_cfg=do_cfg,
        cfg_scale=cfg_scale,
        sampler_name=sampler,
        n_inference_steps=num_inference_steps,
        seed=seed,
        models=models,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=tokenizer,
    )

    # Salvar imagem
    output_path = "images/generated_image.png"
    os.makedirs("images", exist_ok=True)
    
    output_pil = Image.fromarray(output_image)
    output_pil.save(output_path)
    print(f"Imagem salva em: {output_path}")
    
    # Mostrar imagem (se possível)
    try:
        output_pil.show()
    except:
        print("Não foi possível abrir a imagem automaticamente")

if __name__ == "__main__":
    main()
