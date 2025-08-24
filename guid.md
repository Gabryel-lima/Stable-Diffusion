# PyTorch Stable Diffusion

Implementação PyTorch do Stable Diffusion do zero.

## Download de Pesos e Arquivos do Tokenizer

1. **Download do vocab.json e merges.txt**:
   - Acesse: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main/tokenizer
   - Salve os arquivos na pasta `data/`

2. **Download do v1-5-pruned-emaonly.ckpt**:
   - Acesse: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main
   - Salve o arquivo na pasta `data/`

## Modelos Fine-tuned Testados

Apenas baixe o arquivo `.ckpt` de qualquer modelo SD fine-tuned (até v1.5):

- **InkPunk Diffusion**: [https://huggingface.co/Envvi/Inkpunk-Diffusion/tree/main](https://huggingface.co/Envvi/Inkpunk-Diffusion/tree/main)
- **Illustration Diffusion (Hollie Mengert)**: [https://huggingface.co/ogkalu/Illustration-Diffusion/tree/main](https://huggingface.co/ogkalu/Illustration-Diffusion/tree/main)

## Agradecimentos Especiais

Agradecimentos especiais aos seguintes repositórios:

- [https://github.com/CompVis/stable-diffusion/](https://github.com/CompVis/stable-diffusion/)
- [https://github.com/divamgupta/stable-diffusion-tensorflow](https://github.com/divamgupta/stable-diffusion-tensorflow)
- [https://github.com/kjsman/stable-diffusion-pytorch](https://github.com/kjsman/stable-diffusion-pytorch)
- [https://github.com/huggingface/diffusers/](https://github.com/huggingface/diffusers/)
