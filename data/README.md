# Data Folder

This project uses the public UCI Bank Marketing dataset.

Preferred automatic source:

https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip

The training script will try to download and extract this file automatically if no dataset CSV is found.

## Manual Download Instructions

If automatic download does not work:

1. Visit the UCI Bank Marketing dataset page:
   https://archive.ics.uci.edu/dataset/222/bank+marketing
2. Download the Bank Marketing dataset zip file.
3. Extract the zip file.
4. Copy one of the following files into this `data/` folder:
   - `bank-additional-full.csv` preferred
   - `bank-full.csv`
   - `bank.csv`
5. Run the project again:

```bash
python -m src.main
```

The target column must be named `y`, where `yes` means the customer subscribed to the term deposit and `no` means they did not.
