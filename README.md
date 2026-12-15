# EMIR

Code and configuration for the EMIR training and evaluation pipeline.
Datasets, model checkpoints, generated results and logs are excluded from this repository.

Install dependencies:

```bash
pip install -r requirements.txt
```

Place input designs in `data/raw`, then prepare the data and train:

```bash
python prepare_data.py --overwrite --workers 4
python train.py --config config.json --gpu 0
```

To evaluate, provide a compatible checkpoint and evaluation designs, then run:

```bash
python test.py --config config.json --checkpoint path/to/model.pth --gpu 0 --output-json path/to/metrics.json
```
