## STGCN (PyTorch)

Small STGCN codebase for spatio-temporal forecasting.

### Layout

`main.py`: train + test entry
`model/`: model code (`layers.py`, `models.py`)
`script/`: dataloaders + utilities

### Install

bash
pip install -r requirements.txt


### Data (default: `mydata`)

Put files under `./data/`:

`single_feature.csv`: first column `Date`, remaining columns are node time-series
 `adj.csv`: edge list with 3 columns `[src, dst, weight]` (node ids start from 0)

### Run

bash
python main.py --dataset mydata


Outputs (saved in the working directory) include `best_model.pt` and several `.png/.csv` artifacts.

