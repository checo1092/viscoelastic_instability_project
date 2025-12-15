# Proyecto final — Introduction to Deep Learning

**Profesor titular:** Antonio Alarcón Paredes  
**Profesor auxiliar:** Noé Oswaldo Rodríguez Rodríguez  
**Estudiante:** Sergio Delgadillo Marín  

Este repositorio contiene scripts y modelos para trabajar con el dataset **`viscoelastic_instability`** de **The Well** (PolymathicAI). Incluye:

- Instrucciones para instalar The Well, descargar/streaming de datos y correr un ejemplo oficial.
- Un script de visualización para generar figuras de entradas/salidas del dataset.
- Un script de entrenamiento reproducible con las variantes arquitectónicas propias implementadas (ConvNeXt-style U-Net, CBAM, ConvLSTM, regularización por gradientes).

---

## 1) Instalar The Well y preparar el dataset

### 1.1 Crear entorno (Conda, Python >= 3.10)

```bash
conda create -n thewell python=3.10 -y
conda activate thewell
python -m pip install -U pip
```

### 1.2 Instalar The Well

Opción A (PyPI):

```bash
pip install the_well
```

Opción B (desde fuente):

```bash
git clone https://github.com/PolymathicAI/the_well
cd the_well
pip install .
```

Si vas a ejecutar los *benchmarks* oficiales, instala dependencias extra:

```bash
pip install the_well[benchmark]
```

### 1.3 Descargar datos localmente (recomendado si vas a entrenar)

Una vez instalado `the_well`, descarga el dataset en un directorio dentro de tu **HOME**:

```bash
mkdir -p ~/the_well_datasets
the-well-download --base-path ~/the_well_datasets --dataset viscoelastic_instability --split train
```

Repite para los splits que necesites:

```bash
the-well-download --base-path ~/the_well_datasets --dataset viscoelastic_instability --split valid
the-well-download --base-path ~/the_well_datasets --dataset viscoelastic_instability --split test
```

### 1.4 Alternativa: streaming desde Hugging Face (sin descarga)

Puedes usar `hf://datasets/polymathic-ai/` como `base-path` en tus scripts.

> **Nota (recursos oficiales):**  
> - Repositorio oficial: https://github.com/PolymathicAI/the_well  
> - Documentación oficial: https://polymathic-ai.org/the_well/  
>
> Para información más detallada sobre el dataset, instalación, configuración de *benchmarks* y referencias técnicas, consulta directamente los recursos oficiales.


---

## 2) Correr el ejemplo mínimo oficial de The Well

Este ejemplo valida que puedes instanciar el dataset y leer un batch:

```python
import os
from the_well.data import WellDataset
from torch.utils.data import DataLoader

trainset = WellDataset(
    well_base_path=os.path.expanduser("~/the_well_datasets"),
    well_dataset_name="viscoelastic_instability",
    well_split_name="train",
)

train_loader = DataLoader(trainset, batch_size=1)

for batch in train_loader:
    print(batch["input_fields"].shape, batch["output_fields"].shape)
    break
```

---

## 3) Correr el benchmark oficial (Hydra) de The Well

The Well incluye un *training script* para benchmarks basado en Hydra. Ejemplo oficial:

```bash
cd the_well/benchmark
python train.py server=local data=viscoelastic_instability
```
---

## 4) Visualización del dataset 

Este repositorio incluye un script que genera:

- `input_fields.png`: grilla por **campo** (filas) y **tiempo de entrada** (columnas).
- `output_fields.png`: grilla por **campo** para el siguiente paso (t+1).
- `last_vs_target.png`: comparación rápida de la **última entrada** vs **objetivo** (t+1).



```bash
python scripts/visualize_visco.py \
  --base-path ~/the_well_datasets \
  --dataset viscoelastic_instability \
  --split train \
  --index 42 \
  --outdir outputs/viz
```

---

## 5) Entrenar modelos con las configuraciones de este repositorio

Este repositorio entrena un modelo tipo **U-Net con bloques estilo ConvNeXt**, con dos variantes listas:

- Baseline (`configs/visco_baseline.yaml`): ConvNeXt-style U-Net.
- Variante (`configs/visco_cbam_convlstm.yaml`): ConvNeXt-style U-Net + **CBAM** + **ConvLSTM** (en el *bottleneck*) + **regularización por gradientes**.

### 5.1 Instalación de dependencias del repo

```bash
pip install -r requirements.txt
pip install -e .
```

### 5.2 Entrenar 

```bash
python scripts/train_visco.py \
  --config configs/visco_cbam_convlstm.yaml \
  --base-path /ruta/a/datasets \
  --workdir outputs/train_cbam_convlstm
```

### 5.3 Salidas del entrenamiento

En `--workdir` se guardan:

- `checkpoints/last.pt`: último checkpoint.
- `checkpoints/best.pt`: mejor checkpoint (según VRMSE validación).
- `logs/train_log.csv`: bitácora por época (train/valid, tiempo, configuración).

---

## 6) Evaluar un checkpoint oficial (UNetConvNext) sin entrenar

Si no quieres entrenar, puedes evaluar el checkpoint oficial de The Well (Hugging Face):

```bash
pip install -r requirements.txt
pip install -e .

python scripts/eval_pretrained.py \
  --dataset viscoelastic_instability \
  --base-path hf://datasets/polymathic-ai/ \
  --split test \
  --outdir outputs/eval_pretrained \
  --alpha 1.0 \
  --beta 0.0
```

`alpha` pondera VRMSE, y `beta` pondera el error en gradientes espaciales.
