# Stable Diffusion - Implementação em PyTorch

Este projeto contém uma implementação completa do Stable Diffusion em PyTorch, incluindo todos os componentes principais: UNet, VAE, CLIP e pipeline de geração.

## 📋 Pré-requisitos

- Python 3.11.3
- PyTorch 2.0.1
- CUDA (opcional, para aceleração GPU)

## 🚀 Instalação

1. **Clone o repositório e instale as dependências:**
```bash
pip install -r requirements.txt
```

2. **Baixe o modelo Stable Diffusion v1.5:**
   - Você precisa do arquivo `v1-5-pruned-emaonly.ckpt` (aproximadamente 4GB)
   - Coloque-o na pasta `data/`
   - Os arquivos `vocab.json` e `merges.txt` já estão incluídos

## 🎯 Como Executar

### Opção 1: Script Python (Recomendado)
```bash
python run_demo.py
```

### Opção 2: Jupyter Notebook
```bash
cd sd
jupyter notebook demo.ipynb
```

### Opção 3: Demo de Adição de Ruído
```bash
cd sd
jupyter notebook add_noise.ipynb
```

## ⚙️ Configurações

### Dispositivo
O script detecta automaticamente o melhor dispositivo disponível:
- **CUDA**: Para GPUs NVIDIA (mais rápido)
- **MPS**: Para GPUs Apple Silicon
- **CPU**: Fallback (mais lento)

### Parâmetros de Geração
- `prompt`: Descrição da imagem desejada
- `cfg_scale`: Controle de aderência ao prompt (1-14)
- `num_inference_steps`: Número de passos de denoising (20-100)
- `seed`: Semente para reprodutibilidade

## 📁 Estrutura do Projeto

```
Stable Diffusion/
├── data/                    # Arquivos do modelo
│   ├── v1-5-pruned-emaonly.ckpt
│   ├── vocab.json
│   └── merges.txt
├── images/                  # Imagens geradas
├── sd/                      # Código fonte
│   ├── attention.py         # Módulos de atenção
│   ├── clip.py             # Modelo CLIP
│   ├── ddpm.py             # Sampler DDPM
│   ├── decoder.py          # Decoder VAE
│   ├── diffusion.py        # UNet e pipeline
│   ├── encoder.py          # Encoder VAE
│   ├── model_loader.py     # Carregador de modelo
│   ├── pipeline.py         # Pipeline principal
│   └── demo.ipynb          # Demo interativo
├── run_demo.py             # Script executável
└── requirements.txt        # Dependências
```

## 🎨 Exemplos de Uso

### Text-to-Image
```python
prompt = "Um gato esticando no chão, altamente detalhado, ultra nítido, cinematográfico"
output_image = pipeline.generate(
    prompt=prompt,
    cfg_scale=8,
    n_inference_steps=50,
    seed=42,
    models=models,
    device=DEVICE
)
```

### Image-to-Image
```python
input_image = Image.open("images/input.jpg")
output_image = pipeline.generate(
    prompt=prompt,
    input_image=input_image,
    strength=0.8,  # 0.0-1.0
    # ... outros parâmetros
)
```

## 🔧 Solução de Problemas

### Erro: "Arquivo do modelo não encontrado"
- Baixe o modelo Stable Diffusion v1.5
- Verifique se está na pasta `data/`

### Erro: "CUDA out of memory"
- Reduza `num_inference_steps`
- Use `device="cpu"` temporariamente

### Performance lenta
- Use GPU se disponível
- Reduza `num_inference_steps`
- Use `cfg_scale` menor

## 📚 Recursos Adicionais

- **Diagramas**: Veja `Stable_Diffusion_Diagrams_V2.pdf` para entender a arquitetura
- **Customização**: Modifique os parâmetros em `run_demo.py`
- **Experimentação**: Use o notebook para testes interativos

## 🤝 Contribuição

Este é um projeto educacional. Sinta-se à vontade para:
- Reportar bugs
- Sugerir melhorias
- Adicionar novos recursos

## 📄 Licença

Este projeto é para fins educacionais. O modelo Stable Diffusion tem sua própria licença.
