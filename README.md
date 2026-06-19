# Projeto 07 - Classificacao de Imagens com ResNet-50 (MindSpore)

Projeto do Lab 07 (ES510 - Introducao a IA, UFPE) para classificacao de flores com ResNet-50 e transfer learning.

## Objetivo

Construir um pipeline de ponta a ponta:

- leitura e preprocessamento de dados de imagem;
- arquitetura ResNet-50 para 5 classes;
- treino com checkpoint e avaliacao;
- predicao no conjunto de teste.

## Estrutura

```text
07/
├── README.md
├── requirements.txt
├── docs/
│   └── [ES510]_Lab7.pdf
└── src/
    ├── a.py
    ├── b.py
    ├── c.py
    ├── model.py
    ├── validate.py
    └── README.md
```

## Requisitos

- Python 3.7
- MindSpore 1.7.1 (CPU wheel no requirements.txt)
- easydict, numpy, matplotlib, ipykernel

## Setup

No PowerShell, a partir da pasta 07:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dados necessarios

A estrutura esperada em src:

```text
src/
├── flowers/
│   ├── flower_photos_train/
│   │   ├── daisy
│   │   ├── dandelion
│   │   ├── roses
│   │   ├── sunflowers
│   │   └── tulips
│   └── flower_photos_test/
│       ├── daisy
│       ├── dandelion
│       ├── roses
│       ├── sunflowers
│       └── tulips
└── model_resnet/
    └── resnet50_ascend_v170_imagenet2012_official_cv_top1acc76.97_top5acc93.44.ckpt
```

Consulte src/README.md para links oficiais de download.

## Execucao

Na pasta 07/src:

1) Preparacao e verificacao de dados:

```powershell
python a.py
```

2) Treino e avaliacao:

```powershell
python b.py
```

3) Predicao com checkpoint treinado:

```powershell
python c.py
```

4) Validacao estrutural rapida:

```powershell
python validate.py
```

## Resultado esperado

- modelo ResNet-50 instanciado para 5 classes;
- treino com geracao de checkpoints;
- acuracia de referencia proxima ao material do laboratorio (dependente do ambiente).

## Observacoes

- treino em CPU pode ser demorado;
- confirme caminhos de dataset e checkpoint antes de executar b.py e c.py;
- mantenha consistencia da versao Python 3.7 para compatibilidade do MindSpore 1.7.1.

## Arquivos-chave

- src/model.py — arquitetura ResNet-50 completa
- src/a.py — imports, configuração e pipeline de dados
- src/b.py — treinamento e avaliação
- src/c.py — predição com modelo treinado
- src/validate.py — validação estrutural
- src/questoes.py — respostas da questão do Lab (camadas, épocas, classes)
